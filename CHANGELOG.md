# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Fold the log by default to give the plot more height. **Show log** in the status bar opens it, counts unread
  messages and changes when one is a warning or error. Warnings and errors are now marked as such in the log.
- Show fit parameter values in full in a narrow **Fit** dock: the **Bounds** columns of the **Single** tab are now off
  by default. A choice you have already made is kept.
- Keep **Fit**, **Run series**, **Run grouped fit** and **Build Scan** in view at the bottom of the **Fit** dock while
  its page scrolls, with **Stop**, a progress bar and a short verdict beside them.
- Shorten the **Fit** dock pages. **Rename…**, **Delete…**, **Duplicate** and **Compare…** are now in a **⋯** menu, and
  **Batch members** is one line with a **Choose…** button that opens the list of runs.
- List failed and flagged runs first in batch results, mark failed runs **✗** instead of **⚠**, and fold series of more
  than 12 runs.
- Give the y parameters in **Parameters** a row of their own, so that several fit on one line. **Subplots**,
  **Overlay**, **Table** and **⋯** are together on the row below.
- Shorten long run titles in the data browser in the middle, so that the end that tells runs apart stays visible.
- Fit **Run**, **Title**, **T (K)** and **B (G)** in the data browser at its default width. Group and phase headers
  span the table and give the range of temperature or field with the run count, and **+ Column** above the table
  replaces the **+** beside it.
- Find runs in the data browser by typing part of a run number or title above the table. The line below the table says
  when a filter is active, group headers count their matches, and **Clear** removes every filter.
- Export the main plot as a PDF, SVG, PNG or EPS figure with the matplotlib script and data that draw it, using
  **Export figure…**. The script runs without Asymmetry, and no GLE installation is needed.
  It comes first in every export menu; the GLE entries remain. EPS has no transparency, so overlapping fills hide
  each other there.
- Export parameter trends in the same way with **Export figure…** in the **⋯** menu of **Parameters**, including
  transformed axes, horizontal errors, fitted ranges, components and phase shading.
- Export the group fits and local parameters of the **Global Parameter Fit** window in the same way: **Export fits**
  and **Export plot(s)** are now menus with **Export figure…** and **Export to GLE…**.
- Give the fitted range its unit in exported trend curves for every x axis, such as Angle or another parameter, and
  mark which coefficients of a cross-group fit were shared. Only field and temperature had units.
- Name the fitted coordinate, such as 1/T (K⁻¹), for a cross-group fit made on transformed trend axes, in the
  **Global Parameter Fit** window, its dialog and its exports. They named the untransformed axis, and a group field or
  temperature could be transformed too. A refit now keeps the transforms of the original fit.
- Keep the **Fold** of a single trend fit against Angle. Its curve is hidden under another fold instead of being drawn
  over the wrong points, and exports name the fold. An automatic refit no longer uses run numbers once the Angle column is
  removed.
- Keep the **Fold** of a cross-group fit against Angle. Refitting or editing it used the fold the trend showed at the
  time, and editing from stored data could save the wrong fold in its label.
- Draw the fit to a spectrum in the right place when the frequency axis shows field, a shift or ppm. It stayed at its
  position in MHz on screen; exports were correct.
- Name the **Common** reference in the `Reference field:` header of exported spectra when the axis is shifted by it. The
  header gave the run's own field.
- Support Python 3.14 for the library, CLI and Python extras, and allow NumPy up to 2.5. On macOS and Linux `aarch64`,
  the `hdf4` and `all` extras have no Python 3.14 wheels; the installation guide lists alternatives.
- Advise upgrading or removing Numba when fits fail because it does not support the installed NumPy. The message
  suggested downgrading NumPy.
- Keep a collapsed group in the data browser when a column filter matches any of its runs. Every collapsed group
  disappeared, and the filter dialog left out the values of its runs.
- Keep the **Fourier** or **MaxEnt** tab in front when a project saved in a frequency view is reopened. **Fit** or
  **Parameters** covered it, even in a project with no fits.
- Stop late bins with few or no counts from distorting grouped FFTs, **Auto Phase** and MaxEnt after a background or
  deadtime correction. **Auto Phase** could be shifted, or reject high-field runs such as those from HAL-9500. Saved
  results are marked historical.
- Correct the relaxation rates of `DiffusionLF_1D`, `DiffusionLF_2D` and `DiffusionLF_3D`. At slow diffusion or high
  field they could be too small, too large or negative, most of all in 1D; refit trends that used these models.
  Saved results are marked historical. The `ASYMMETRY_DIFFUSION_QUAD` environment variable is removed.
- Correct `BallisticLF_1D`, `BallisticLF_2D` and `BallisticLF_3D` rates. The 1D rate was up to 3.6% low below
  ω = 2 `D_hop`, stepped up there, and was up to 50% low just below the band edge. Rates are now zero above the edge.
  Saved results are marked historical; refit those trends.
- Share a Batch parameter within sets of similar runs with the new **Per set** type: the Red and Green periods of a run,
  or runs at the same temperature or field. Its trend has one point per set.
- Show the Red and Green periods of a two-period run as rows of their own in the Data Browser, so both can be
  selected, overlaid and fitted. Saved projects reopen each row on its period.
- Apply a custom-column value typed on a two-period run to its Red and Green rows, so trends of either period can use
  it. A period row can hold its own value instead, and clearing it returns the run's.
- Keep the text typed in custom columns and **Angle (°)** when a file that is already open is loaded again. Updating
  the file cleared it for all of that file's runs.
- Give every run in an overlay its own colour, and mark Red with filled and Green with open circles when an overlay
  shows both. GLE exports use the same colours and markers.
- Fit the silicon photo-μSR walkthrough with two Batch series, holding one amplitude shared by all the dark periods.
  Its script, figures, rates and carrier lifetime are updated to match.
- Keep several integral scans in one project. **New Scan** builds another from the selected runs with the active scan's
  baseline and peak settings, and chips above the plot switch, rename and delete scans.
- Name integral-scan peaks. Names are kept when another peak is removed, and renaming a peak keeps its fit.
- Overlay integral scans with Shift+click on their chips, and trend their fitted peaks against temperature with
  **Trend peaks**. Peaks are matched by name, and the trend is marked when a source scan changes.
- Use the table value for every run when a Batch parameter is **Fixed** or **Global**. Values left in **Per-run seeds…**
  from when it was **Local** were still used, and were not saved with the series.
- Mark the project as changed when a fit series is renamed or deleted, so the change is not lost on closing.
- Fit the precession field of `OscillatoryField` in both fit wizards. It was held at the run's recorded field, or in the
  Global Fit Wizard at the value entered in the fit tab. Saved wizard results are marked historical.
- Start each `Oscillatory`, `Bessel` and `OscillatoryField` term of the current model on its own detected line in both
  fit wizards. Two terms could settle on one line, and the Global Fit Wizard could start every run at the fit tab's
  default frequency. Saved wizard results are marked historical.
- Count only fitted parameters when the Global Fit Wizard ranks series fits. A field held at its recorded value was
  counted as fitted, which could change the recommended model, sharing pattern or phase boundaries. Saved rankings
  keep their original count and are marked historical.
- Apply a field that the Global Fit Wizard held at each run's recorded value as **File** instead of **Local** or **Global**.
- Keep fixed parameters at their values in fit wizard searches. The Global Fit Wizard could fit a run at a
  neighbouring run's field, or every run at the field value entered in the fit tab. Saved wizard results are marked
  historical; run the analysis again before applying them.
- Install the agent skill for both Codex and Antigravity with a plain `asymmetry skill install`. `--agent codex`
  now selects `~/.codex/skills/`; update or remove an earlier Codex install in `~/.agents/skills/` without `--agent`.
- Refuse cleanly when `asymmetry skill uninstall` meets a symbolic link it did not create.
- Record errors from delayed interface updates in the application log on Windows and Linux; they could be lost or logged as an unrelated error.
- Allow Poisson count fits with a deadtime table applied. The fit keeps the raw counts and scales the
  model by the fraction of events recorded, which avoids the background bias of Gaussian fits at low counts.
- Stop plots logging `findfont: Font family 'Noto Sans Mono' not found.` on computers without that font.
- Prevent a possible desktop crash when a finished background task held the last reference to its window.
- Prevent a possible desktop crash during background fits by releasing discarded interface objects only on the main thread.
- Open the desktop application over ten seconds sooner on the first macOS launch by listing plot fonts directly.
- Open the desktop application sooner from Python installations by skipping PySide's source checks.
- Keep the application working when a user plugin selects PySide's `snake_case` names, in the
  installed application and on PySide6 6.8.3 to 6.10.1.
- Open the installed desktop application faster by keeping the plot font list between launches.
- Open the first project sooner by loading SciPy, h5py and iminuit in the background after the window appears.
- Open a project without also opening its Global Parameter Fit and joint-fit windows. Open them from the **Analysis**
  menu; their results, display settings and annotations are kept.
- Free a project's memory when its tab closes instead of at the next load in another tab.
- Speed up the fast test tier by reserving 21 expensive regressions for standard, full and focused runs.

- Keep the Bunch control visible at the default window width and group toolbar captions with their controls.

- Remove unused Python functions with no callers: `slice_to_good_window`, `vortex_lattice_powder_relaxation`
  (use `vortex_lattice_relaxation(..., powder=True)`), `ExactStructureFitter`, `ExactCandidateFit`,
  `candidate_template_keys` and `recommendation_template_keys`.

- Keep the locked Asymmetry version in sync with each release so `uv sync --locked` accepts the tagged checkout.
- Reopen the main window at the size, maximised state and, where the desktop allows, position it had when you last quit.
- Correct exports from the Global Parameter Fit window. Per-group files named the wrong x quantity, groups at the same
  temperature or field were merged into one row, similarly named groups overwrote each other's files, and a custom
  group variable was labelled as temperature or field. Hidden groups were exported too, and fit curves could have the wrong
  point spacing, as in the study comparison. Export affected fits again.
- Correct GLE exports of a single projection and of the rotating frame. They were labelled `Asymmetry (%)`, and a
  single projection could be drawn with the wrong y limits.
- Stop a line break in a run title, comment or label from adding false data rows to exported tables.
- State the model, parameter values, errors and roles, fitted range, statistic and Asymmetry versions in every exported
  curve file. Fits reopened from a project and count fits exported without them.
- Record the Asymmetry version that made each trend and **Global Parameter Fit**, and state it in their exports. Projects
  no longer store a second copy of a fit's values with its plotted curve.
- Require matplotlib 3.8 or later for the `gui` and `agent` extras.

## [0.30.0] - 2026-12-07

- Allow constrained Windows x64 source installs to use pyhdf wheels that bundle the HDF4 runtime.

- Allow Windows Python installations of the GUI to use PySide6 6.11 and 6.12.

- Fix single-period grouped count fits and tail-background checks so changing the active
  detector pair no longer shifts the selected groups' good-bin window on runs with
  per-detector time-zero offsets.

- Fix automatic FFT computation and project replay after changing detector pairs on runs with
  per-detector time-zero offsets so valid detector timing is used consistently.

- Fix exported fit reports and period-reduction recipes to report each selected period's original
  `Data period:` and `DAE period:`, and label reduced-data-only indices separately as `Reduced period:`.

- Raise the Linux GUI PySide6 upper bound to `<6.13` so Ubuntu installations can resolve PySide6 6.12.1.

- Update the macOS GUI to PySide6 6.12.1 to improve stability during native accessibility scans.

- Fix MaxEnt ZF/LF mode (`mode="zf_lf"`) to estimate a joint `α`-coupled unpolarised baseline
  (preserving static tails) and fit tied 1:1 fractional amplitudes and backgrounds jointly.

- Align user documentation with `docs/STYLE.md` (unspaced `%`, British spelling, Greek `μ`, APS
  citations, trailing `References`, no repo internals) and enforce post-`References` / `tools/` hygiene gates.

- Complete NumPy-style parameter/return docstrings (types, shapes, units) across public
  `asymmetry.core` APIs, standardise British prose, and block internal WiMDA identifiers in API HTML.

- Curate the public API reference: unify autodoc/Napoleon policy, trim GUI docs to launch/shell
  entry points, add workflow/CLI/t0/Fourier/MaxEnt/instrument-profile pages and return dataclasses,
  deduplicate symbols, and fix docstring markup and built-HTML hygiene.

- Improve onboarding signposts (μSR primer callouts, PSI continuous-beam guidance, hoisted
  loading/project usage, collapsible numerical/memory details) and sync reference/workflow
  documentation facts and verbatim GUI labels with the current application.

- Document specialist analysis equations (MaxEnt, FFT, count-domain, ALC/RF, radical, diamagnetic,
  and dipolar models) and add a seven-trap convention table with cross-linked owning-page warnings.

- Fix fit-model parameter units (`nu` in `µs⁻¹` for time-domain models, `MHz` for `Redfield`;
  `DiffusionLF_*`/`BallisticLF_*` angular `A` in `µs⁻¹`), `Abragam` TF tagging, and `2π` parity, equations, and citations in docs.

- Report `{n} bins used` for unpacked **Decay balance** and **Count ratio ΣF/ΣB** calibrations
  (reserving `{n} packed bins used` for **Diamagnetic**) and complete data-reduction equations and comparisons.

- Clarify instrument review pages and SVGs with preset legends, active-vs-context
  styling, unverified beamline tags, MuSR's 90° LF/TF notes, and a reviewer checklist.

- Speed up documentation page loads by deferring scripts, loading lead figures eagerly,
  typesetting off-screen equations lazily, and serving lossless WebP screenshots.

- Split oversized docs into dedicated MaxEnt, CLI, deadtime, instrument-geometry, and simulation
  pages; swap raster ISIS schematics for generated SVGs and prune unused theme fonts and `_sources/`.

- Fix crashing and fraction-scaled Python examples across the documentation and
  clarify grouped count-domain objective and model contracts.

- Open one or more saved `.asymp` projects directly from the command line via
  `asymmetry-gui [project.asymp ...]`, forwarding paths to a running window and
  focusing any already-open tab.

- Move multi-series and multi-parameter trend legends into a compact wrapping strip
  above the **Parameters** plot so overlaid plots keep full width at default dock width.

- Pin the Data Browser's **Run** column on the left while scrolling horizontally
  through metadata and custom columns so run identity stays visible during edits.

- Keep the **Parameters** dock plot and actions (**Table**, **⋯**, **+**, **Subplots**, **Overlay**)
  visible at default width, with a scrollable single-row strip of compact scan/group chips and hover run details.

- Keep the visible **Single** model and parameter edits when changing the
  **Fit range** on the current run in either the time or frequency domain.

- Put the **Model Fit** dialog's editable coefficient table directly below the
  selected range and model (above fit results and **Suggest next point**).

- Attribute the plot and Detector Layout transverse-grouping advisory to the
  recorded field tag (`File tag: TF · If transverse, consider …`) rather than
  stating the run's geometry unconditionally.

- Dismiss the startup **Untitled Project Autosaves** progress sheet cleanly once
  **Discard** or **Recover** finishes so a completed sheet no longer reappears
  over the workspace.

- Clarify the Grouping window's time-zero summary (`File bin … · Detected bin … · Median Δ …`)
  and explain the common alignment anchors, median detector shift, method, and spread in its tooltip.

- Restore the κ-Cl MaxEnt figure in the Fourier guide and show its χ² plateau
  outcome. Keep the full rejected-candidate reason visible in the Fit Wizard figure.

- Use the operating system’s display scaling throughout the desktop app and
  remove **View → UI Scale**.

- Walk through the desktop static LF-KT preset fit and identify the separate
  simulated inputs used for the illustrated result.

- Reassigning a run to a grouping profile applies that profile's detector
  pair and the run's timing for those channels. A failed or canceled move
  keeps the prior assignment and reduction.
- Applying timing edits to a Grouping override re-reduces only the edited run.
  MaxEnt's **Apply to grouping** immediately re-reduces the run with its fitted deadtime.

- Keep the exact time bins when opening and refitting a saved single fit on
  matching inputs, even when the displayed fit bounds are rounded.
- Restore the **Single** fit range when reopening a project so the editor,
  refit and exported fit report agree.

- **Fit deadtime** in MaxEnt explains why calibration failed and identifies
  the first affected detector when available.

- Fix a Qt error when switching to **MaxEnt** after opening **Fit**.

- Fit-report, MaxEnt and NeXus save dialogs open in the last export folder,
  and project dialogs remember their own folder.

- **Open Project…** defaults to **All files (*)**. Synthetic generation confirms
  its template, and MaxEnt reconstruction shows its source run and detector groups.

- Exported fit reports give parameter units, the data file and its reduction
  settings, and mark fits that no longer match their data as historical.

- Show disqualified Fit Wizard candidates below the recommendation, with their
  reasons on the row and residual checks labelled independently.
- Label marginal poor fit verdicts "poor (near 1 at high ν)" in amber and
  explain the confidence band on hover.
- Show the applicable Single fit's statistic in the status bar and clear it
  when the active run or representation has no matching fit.

- The Grouping window can be maximised and reopens at its last size.

- Report small MaxEnt χ² changes as a plateau and retain the better finite
  spectrum and its diagnostics when a cycle is rejected.

- Keep Batch results visible after recording and when reopening frequency fits,
  and retain member quality flags in parameter trend exports.
- Collect a shared Batch-fit parameter and its standard error across series
  at their file temperature setpoints, with saved source-fit provenance.
- Keep fitted trend curves and range summaries in their fitted coordinates
  when switching series or reopening a project.
- Include fitted trend models, ranges, coefficients, uncertainties, units and
  fit statistics in the **Export TSV…** comments above the per-run observations.
- Keep Fit Parameters card titles, transform buttons and the **⋯** export menu
  visible in a narrow inspector when an axis uses a long custom expression.
- Report fitted polynomial minima and maxima with available location errors
  in the trend dialog and CLI.

- A `Linear` trend model can fit a negative slope. Trend bounds follow each
  component's own domain.

- Keep multi-run project opens responsive, with progress through workspace
  restoration and cancellation during data preparation and run application.

- Switch to Individual groups without waiting for grouped fit preparation,
  and avoid grouped count processing on FFT and F-B view switches.

- Keep the toolbar, plot, inspector and status bar on the same view when
  a view is clicked during a slow switch.

- Reopen saved runs without a grouping profile with the same grouping and data,
  so their saved fits stay current.
- Rebuilding an integral scan over the same axis keeps its baseline regions
  and peaks and marks their fits for refitting.

- Build the integral scan from the runs selected in the Data Browser, even
  while a Batch series is open.

- Offer to recover unsaved untitled projects after a crash, keep a separate
  autosave for each project tab, and write the first autosave sooner.

- Report fitted frequency spacings descriptively and require a separate
  model comparison to assess spectral line multiplicity.
- Use fitted frequency covariance for CLI line-spacing uncertainties and
  label spacings whose uncertainty is unavailable.

- Show how to run a GUI model expression in Python and interpret the units
  and asymmetry returned by standalone fit models.

- Label the Re₆Zr transverse-field trend as the fitted Gaussian linewidth
  and explain how its fit and width convention compare with the published analysis.

- Use one silicon rate calibration for the carrier-lifetime figures and show
  how rate errors and shared calibration uncertainty affect the result.

- Disable F–B fitting when bunching or the fit window leaves no bins, and show
  the reason in the status bar.

- Show how to fit the three-field Al-LLZ measurements and check the sensitivity
  of the activation energy to the temperature interval and plateau estimate.
- Add a CLI walkthrough that fits all 13 Al-LLZ field triplets and exports their
  shared fluctuation rates and uncertainties for the Arrhenius slope check.

- Use supplied errors consistently in trend and field-scan fits, and offer an
  explicit half-median error floor for single-series and cross-group trends.
- FFT fits record their effective bin weights in saved results and reports.
  Exploratory unit-weight fits report a residual sum of squares without parameter errors.

- Explain when trend weights or insufficient residual degrees of freedom make
  a χ² quality verdict unavailable, while retaining fitted values and the raw objective.
- Preserve fixed parameters and count the fitted shared parameters in each
  diagnostic residual statistic of a block-separable grouped fit.

- Keep Knight shifts and composite fit values visible when a required uncertainty
  is unavailable, and use recorded covariance to recover missing marginal errors.
- Use residual scatter for unweighted Clogston–Jaccarino slope and intercept
  errors and mark them unavailable when only two usable points determine the line.
- Explain how the corannulene integral scans give half-recovery fields and
  which independent calibration an absolute muonium fraction requires.

- Show how to compare and export the two BiSCCO linewidth scans, with a
  penetration-depth estimate conditional on the normal-state and vortex models.

- Put desktop downloads and supported data formats near the top of the README
  and show how to fit arrays in the API cookbook.

- Add machine-readable citation metadata for researchers citing Asymmetry, with an AI-use
  disclosure in the Zenodo description.

- Download fewer assets on the documentation site and wrap long API signatures
  on narrow screens.

- Restore typeset equations and the accompanying explanation in the fit-model
  and superconductivity Python API reference.

- Use the exact Poisson deviance for occupied bins with very small positive
  expected counts, correcting fit estimates and reported deviance in that regime.
- Report Poisson deviance and residuals at the fitted parameters in block-separable
  grouped-series fits.

- Apply display bunching once in **Raw counts** and **Individual groups**, with
  fit overlays and labelled text and GLE exports on the displayed count scale.
- Keep frequency-waterfall data and fit curves aligned in plain-text exports by
  applying the displayed vertical offset to both.

- Keep three project-local **F-B asymmetry** views with independent axis
  settings and **Bunch:** factors across run changes and project reloads.

- Recover marginal errors for coupled global fits with stable curvature at
  strictly interior parameter values near a bound.

- Preserve missing values and return NaN for nonphysical inputs in superconducting
  linewidth conversions. Zero width and infinite penetration depth convert to each other.
- Keep missing depths undefined in time-domain vortex-lattice models and give Brandt
  field fits a positive default lower depth bound.

- Keep the splash responsive while analysis dependencies load in the
  background.
- Show the splash earlier and open the first project window faster by loading
  specialised analysis libraries when their tools are used.
- Load fitting API exports on access and defer specialised optimisation and
  integration solvers until an analysis calls them.

- Keep File → Recent Projects updating across open tabs after saving or
  opening a project.

- Show the histogram snapshot dialog during grouping only when capture takes
  about 400 ms or longer.

- Fit the public ISIS ARGUS copper run 76935 in the Quickstart, then reopen
  the saved project and export its fit report.
- Record the Asymmetry version that produced each fit in exported fit reports.
- Require acquired-data corpus figures for GitHub Pages and retain labelled
  placeholders for local documentation previews.
- Restore the EMU dead-time comparison and the HAL high-field FFT and MaxEnt
  figures using the acquired detector groups.

- Compare matched cold and warm CdS spectra and MaxEnt residuals, with
  literature guides labelled separately from spectral grid maxima.

- Link the worked examples to public Rigi school data and ISIS runs.
- Reduce LiFeAs Sample 1 detector counts before forming asymmetry, and show
  the fit limitations alongside its qualitative spectral broadening.

- Use accepted PSI header temperatures in the Data Browser and fit trends.
- Reproduce the EuO trend from its exported fit series and show how fit range
  and detector balance affect the nickel and molecular-magnet examples.
- Open matching single-period legacy EMU and HiFi files with all-zero grouping
  tables using the editable Longitudinal preset, with an import warning.

- Guide readers through the school examples with named controls, observable
  signals, and the comparisons and caveats needed to interpret the figures.

- Run the full release test gate across six parallel CI runners.

- Export every visible fit curve in plot text and GLE exports, with a separate
  file for each fit and one data table per dataset.

### Added

- Summarise the captured reduction settings in plotted text exports and GLE data sidecars.
- Hover a flagged trend point to see its quality flags.
- Batch series fits show run-by-run progress

- Write unexpected errors and crash tracebacks to a log file, show unexpected
  errors in the window, and add Help → Open Log Folder.
- Open HAL-9500 files with the nine-channel forward-ring readout using
  **Transverse (opposed pairs)** and F1/F5 asymmetry.
- Generate and fit a 12-angle two-site Knight shift scan from **File → Simulate Preset**.
- Add runnable ALC figure examples for the TCNQ temperature series and the
  corannulene resonance, temperature, and half-recovery analyses.

### Changed

- The log follows new messages, opens taller and summarises project source
  checks in one line.
- Launch Asymmetry again to bring the existing window forward with its open
  projects and active tab.
- The batch completion message names runs whose fits failed.
- Show how to reproduce the silicon photo-μSR period fits, calibration, and
  carrier lifetime from the NeXus files or exported GUI fit results.

### Fixed

- Default seeds and model-comparison plots use observations with defined ratios
  and nonzero variance. Those observations also frame the Grouping preview.
- Run surveys report precession as unavailable when a reduction has no usable
  observations.
- Warn about missing run numbers only when at least three distinct runs load successfully.
- Use project File shortcuts from modeless windows such as **Fitted parameters**.
  Project-specific shortcuts select and act on the window's owning tab.
- Opening a data file as a project explains how to open measurement data.
- The χ²ᵣ chip returns when the bound data again matches the open saved fit.
- The α card shows how many packed bins the quick method used.
- Quitting selects and names each unsaved project. **Discard All** skips the
  remaining prompts when several projects have unsaved changes.
- The Fit button stays in place when the save hint appears.
- χ² verdict chips use the same marginal-aware colour as the inline verdict,
  and the band's confidence level prints as 99.9 % instead of 100 %.
- Switching between the MaxEnt and FFT views no longer keeps the other view's Y
  range and clips the spectrum.
- Synthetic runs from built-in templates are selected and logged by template name.
- MaxEnt **Send phases to fit** sends the reconstruction's phases instead of the
  Groups table's fallback seeds.
- Label File-role columns as file values in the trend table and TSV.
- Label the ALC peak seed width B_wid (G) and explain its shape-dependent meaning.
- Show and apply the new pair's file t0 after changing the Forward or Backward group,
  keeping the reduced time axis aligned to the selected detectors.
- Record the source file identity for runs fitted straight after loading so
  reopening a project can verify those sources.
- Refuse to load a different file with an occupied run number, keeping the
  original data and fits and identifying both files in the log.
- Keep a newly loaded run's own instrument and grouping when the project's grouping belongs to
  another instrument, and show grouping errors in the plot instead of the previous run's data.
- Clicking a cell in a horizontally scrolled Data Browser no longer jumps back to
  the first column, so custom-column cells can be double-clicked to edit.
- Open **Grouping** on runs with missing detectors in the authored grouping,
  show the preview diagnostic, and let users repair the membership.
- Returning from the FFT or MaxEnt view no longer replaces the time-domain fit
  range with the frequency range.
- The keyboard shortcut reference describes **Ctrl+Return** as opening the **Fit** panel.
- Default the trend **Model Fit** dialog to `Linear` for hop rates, show registered
  parameter units, and draw the preview on the trend plot's log axes.
- Keep endpoint bins when a time-domain window bound differs from the bin
  centre by floating-point rounding. Saved Single fit overlays cover the
  verified fitted centres.
- **Diagnostic…** is available after the first fit of a freshly loaded run.
- The Grouping window's counts preview numbers bins the same way as its
  controls (1-based for ISIS NeXus files).
- The pulsed-source t0 check no longer warns that the good window starts inside
  the muon pulse because of one detector's late peak.
- The inspector keeps its width when you switch views, and View → Reset layout
  now re-docks the Data Browser and Log and restores the inspector width.
- Load Run Range rescans a typed folder and limits the suggested range to the
  shown prefix.
- EMU and HiFi runs loaded with the standard forward/backward grouping now open
  in Grouping under the Longitudinal preset, with Forward and Backward group names.

### Documentation

- Correct the file menu, MuSR field geometry, detector tooltip, and EMU cubic fit steps.
  Describe the corannulene dips, EuO FFT settings and fit bounds, and the copper bunch reset.
- Workflow pages now name the GUI controls for batch fits, run-range loading, the
  LiFeAs Up/Down reduction, the automatic background seed and multi-run MaxEnt.
- Workflow captions for Ca₃Co₂O₆, PTFE and copper now quote the fit values the
  current version reports.

## [0.29.0] - 2026-11-25

- Derive the analytic RF comparison helper directly from spin perturbation theory,
  with signed branches and finite zero-coupling limits checked independently.
- Describe the current analysis conventions and source references accurately in
  the provenance notice, retaining the original licence boundaries.

- Reuse the selected Inno Setup version when it is already installed.

- Preserve reviewed artwork when generating native installer icons.

- Prepare checked Python distributions and protected PyPI publication alongside
  desktop releases, with a non-publishing installation and native rehearsal.

- Keep the README title rule below the right-aligned logo.

- Use a red-and-blue vector logo throughout the app, Windows and macOS icons,
  documentation, and package pages, with refined small icons for compact displays.

- Clarify AI authorship and scoped validation, simplify the README, and align
  installation guidance across the README, quickstart, and CLI and specialist references.

- Declare beta maturity and make the `all` installation extra include end-user
  features without development tools or CUDA; install contributor tools with `all,dev`.

- Remove unused deadtime planning metadata from the source distribution.

- Put common grouping, Fourier, and parameter-trend tasks before specialist
  reference details, with direct routes from the reference index.

- Organise desktop and command-line reference pages by task, consolidate shared
  project guidance, and put matched operations first in program comparisons.

- Lead practical documentation searches to the deadtime, grouping, and alpha
  calibration guides while retaining exact-symbol API searches, and avoid fetching
  every matching page for a search snippet.

- Label private-data workflow demonstrations and explain the inputs and choices
  to adapt them to readers’ own measurements.

- Correct documentation references and inline mathematics, reserve image space,
  wrap tables, and identify the exact source revision behind API links.

- Walk through a complete synthetic first analysis, including fit checks, saved
  source data, a reopenable project, and a readable result export.

- Align the first-fit walkthrough with current wizard controls and clarify
  period loading, reduction order, and saved-project source dependencies.

- Repair public grouping, calibration, and Fourier examples, and document optional
  dependency installation from the supported Git checkout.

- Qualify LF model interpretations and width units; distinguish processed FFT
  linewidths, count uncertainties, and the limits of symmetric fit errors.

- Identify the synthetic Kubo–Toyabe examples as generic Gaussian fields, with
  an illustrative width, and retain their seeds, parameters, and stable preset keys.

- Use PyPI gleplot 6.0.0 for GLE exports, retaining data markers, translucent
  fills and full-height phase shading with unsmoothed curves and legible labels.

- Consolidate current guidance in the maintained docs and GitHub issues; remove retired planning material.

- Clarify the shipped architecture and instrument-authoring workflow, with an
  executable profile example and explicit GUI lifetime and experiment-planning limits.

- Publish reviewable PSI instrument profiles, preserving GPS readout variants, FLAME direction cues, and HAL grouping conventions.

### Added

- Add project-local **View → Plot display → Connect data points** for time-domain
  spectra, with short-dashed guides, source-based dense selection, and reusable viewport artists.

- Explore an interactive counts-to-result guide with selectable reduction routes,
  counting examples, conditional errors, and accessible static and print explanations.

- Select GPS Individual or Hardware-combined readouts explicitly, retaining saved
  groups and blocking analysis of declared shared-event or unresolved Mobile overlaps.

- Show generated GPS, FLAME, and HAL readout arrangements with beam-only cues,
  selectable unlocated auxiliaries, and downloadable blank numbering templates.

- Add a core API for geometry-relative beam directions and explicit view projection,
  retaining unknown axial viewing sense.

- Expose sourced HiFi and MuSR instrument definitions and review diagrams, keeping
  existing detector memberships, signs, and schematic behaviour.

- Expose sourced EMU instrument definitions and generated review diagrams, keeping
  existing detector grouping and schematic behaviour.

- Expose grouped count seeding and series-recipe fit preparation through Qt-free
  core APIs shared with the desktop fit controls.
- Prepare and replay recorded cross-group parameter fits through the same Qt-free
  core API as the desktop dialog and Refit action.

- Add an isolated desktop diagnostic for synthetic ROOT/HDF4 reduction, fitting,
  checked text export, and meaningful project replay with analytic anchors.

### Changed

- A model carried onto a run with a different applied field says so in its
  **seeds from** tag.

- Reduce CI runtime variability in workflow geometry checks while retaining
  dedicated finite-field model validation.

- Skip statistical Y-bound preparation for held plot axes when browsing or
  redrawing dense spectra, including overlays and subplots.

- Move instrument identity review from the main toolbar to the bottom left of
  Grouping, retaining access through the Analysis menu.

- Retain CI worker exit codes and signals alongside runner-wide OOM counters,
  with explicit unavailable evidence and unchanged test failure behaviour.

- Clarify the detector deadtime table limitation in Poisson count fitting and
  document the supported Gaussian alternative and reference-program workflows.

- Use documented source defaults for fresh unambiguous instruments and the absent-table
  longitudinal MuSR grouping; retain authored single-group raw acquisition for explicit repair.

- Generate instrument review pages and index entries directly from the bundled
  catalogue, preserving their public URLs.

- Retain instrument choices, grouping, calibrations and reference timing on identity
  conflicts; provide explicit identity review without applying a preset.

- Keep model and fit-method evidence in maintained references and synthetic controls;
  clarify shared-amplitude kinetics assumptions and conditional uncertainties.

- Clarify derived-observable model definitions, frequency and width conventions,
  independent checks, and unresolved negative-muon lifetime sources.

- Keep loading and reduction conventions in the maintained reference pages,
  with histogram-first co-add guidance and conditional uncertainty limits.

- Retain CI test-worker timeout and native-crash evidence without masking failed tests.

- Clarify built-in fit-model sources, amplitude conventions and approximation
  limits, including muonium, compressed relaxation and vortex-lattice shapes.

- Clarify grouped-count MaxEnt inputs and radical-correlation line conventions,
  keeping spectral-method guidance in the maintained reference pages.

- Keep unidentified 64- and 96-detector runs on a generic layout and preserve
  stored grouping choices when instrument recognition is inconclusive.

- Keep spectral-moment uncertainty calculations and selected-run extraction responsive
  and cancellable; trend errors use each spectrum's recorded FFT padding.

- Clarify supported approximate comparisons and honest limitations in preliminary
  agent analyses and their evaluation criteria.

- Accelerate weak-field static Gaussian Kubo–Toyabe evaluation and its
  broadened-width fits with a stable Gaussian-moment series.

- Qualify spectral moment and frequency-fit errors/statistics as heuristic approximations,
  retaining their limits in readouts, saved provenance, trends, and data exports.

- Gate desktop publication on isolated scientific journeys through the installed
  Windows and mounted macOS apps, including component omissions and cleanup.

- Desktop builds verify external runtime archives and publish component records,
  final artifact manifests, and checksums checked against downloaded installer bytes.

- Desktop builds replay reviewed platform dependencies and build tools in fresh
  environments, reject version or source drift, and wait for packaged startup smoke.

- Require Python 3.11 or later and verify core-only sdist/wheel installation, CLI
  help, and bundled skill resources on Python 3.11 and 3.12.

- Enforce shrinking module-size and proven owned-attribute probe allowances, with
  explicit Git-base checks locally and immutable event-base enforcement in CI.

- Gate documentation in explicit offline source and publishing modes; reject markup/reference defects while preserving registered optional images and labelled corpus placeholders.

- Distinguish analytic checks, recorded native comparisons, and optional fresh
  execution; configured reference identity or execution failures now fail clearly.

- Document open monitoring issues, their evidence and review requirements, and
  the distinction from deferred work.

### Fixed

- Keep native GLE fonts for single uncertainty bands and component stacks over white;
  preserve transparency for overlapping fills and SVG exports with gleplot 6.1.1.

- Fix saving in-memory synthetic and degraded runs from the Data Browser as verified
  NeXus sources so projects can reopen their counts, grouping settings, and saved fits.

- Release application windows and wrapping layout items before Qt shutdown, and
  reject Python shutdown exceptions in packaged startup checks even on exit zero.

- Continue the Global Fit Wizard's sharing search after a rejected or failed
  proposal, recovering shared widths in longitudinal-field decoupling series.

- Load valid NeXus period-major grouping declarations without discarding each
  period’s memberships; differing two-period groups remain separately selectable.

- Keep observations, complete error bars, and full model/component curves visible
  in GLE fit exports, with independent ranges and fills for both y-axes.

- Prevent a background-task cleanup deadlock that can stall detector timing
  detection and other GUI operations.

- Preserve a pending instrument identity choice by blocking another run's identity
  review until the Grouping window is applied or cancelled.

- Exclude fitted bound hits from Global Fit Wizard surrogate sharing proposals
  while retaining readable bound diagnostics.

- Distinguish selected Data Browser runs from their group tint and mark the
  current run with an arrow, including when focus moves to another control.

- Allow documentation screenshot capture ten minutes to avoid intermittent
  publishing failures.

- Keep Fourier reference fields and compact spectral-moment bounds readable
  when the UI scale is enlarged, without reducing numeric precision.

- NeXus field and temperature metadata honour recognised units while retaining
  permissive loading; Get Info and `info --units` expose file declarations.

- Resolve reciprocal, spatial and field-bin errors in vortex-lattice signals
  over documented sampled parameter ranges, with bounded compact caching.

- Correct Rh, Pd, Ag, Ho and Er negative-muon lifetime defaults to selected
  published measurements, retaining quoted uncertainties and source context.

- Evaluate continuous Gaussian-broadened Kubo–Toyabe widths accurately for broad
  distributions and long windows, with bounded finite-field integration work.

- Keep CLI line separations readable when errors are unavailable or frequencies are fixed.

- Avoid high-field alias growth for narrow Lorentzian Kubo–Toyabe field distributions.

- Evaluate Gaussian and Lorentzian strong-collision Kubo–Toyabe at the requested
  fluctuation rate, with smooth weak-field response, stable exact zero-field
  Lorentzian dynamics, and explicit evaluation-work diagnostics.

- Stabilise static Gaussian longitudinal-field Kubo–Toyabe at weak fields and
  all width scales, including the shared Gaussian-broadened kernel.

- Report marginal global/local errors and member covariance consistently across
  global-fit strategies; retain covariance in saved series and keep unavailable
  derived errors unknown, with diagnostics for covariance and unsupported MINOS.
- Use the series amplitude envelope for automatic wizard search bounds, preserving
  supplied bounds and fixed values.

- Verify unchanged Windows acquisition files consistently after writing or copying,
  while retaining concurrent-change and path-replacement checks.

- Clarify sourced methods comparisons, evidence limits, and current file-loading support; add topic navigation for fitting, Fourier/MaxEnt, and integral scans.

- Refuse known unconverted Gaussian-component widths at Brandt trend fits;
  preserve explicit value/error conversion, captured fit context, and unknown legacy data.

- Use captured counts on fixed native support for internal FFT diagnostics of
  variable-binned runs, keeping fitted observations and original residual statistics.

- Retain pull-diagnostic seeds, failed refits, and actual simulated assumptions;
  replay captured fit settings and report descriptive, explicitly partial summaries.

- Clarify calibration standard errors, separate MINOS intervals, conditional
  assumptions, and the limits of quick-method and comparative precision claims.

- Run integral-scan baseline, peak, and RF fits in cancellable background tasks,
  retaining captured requests and rejecting obsolete results without changing fit history.

- Stop alpha calibration during quick estimation, count preparation, and covariance
  scans; cancel observed source edits while preserving current results and history.

- Rebuild calibration and grouped-fit count observations from the current request
  when an earlier cached asymmetry curve has an unrelated correction failure.

- Preserve quick calibration's resolved detector members and quick/TF source
  exclusions through regrouping and saved history, leaving uncaptured legacy facts unknown.

- Keep saved combination terms and history when a source rebuild cannot reproduce
  their coefficients, rather than replacing an unavailable weighted definition with a unit sum.

- Retain source-run coordinates in period-selected scan recipes and the correct
  result provenance in GLE data files, including labels differing only by case;
  distinguish source settings from captured execution in export headers.

### Added

- Request explicit TF calibration count packing through `CalibrationOptions`,
  independently of science reduction, while retaining fitted support and joint uncertainty.

- Select an explicit logged thermometer in scripts with consistent dataset/run
  temperatures and scan coordinates, retaining original readings and selection context.

- Apply complete instrument grouping presets to datasets through a public scripting
  helper, preserving acquisition inputs and rejecting incompatible captured calibrations.

## [0.28.0] - 2026-11-13

### Fixed

- Preserve integral/ALC baseline, peak, and RF fit results when reopening projects;
  retain settings-only histories without implicitly fitting new results.

- Verify project sources before application and offer explicit history, replacement,
  or cancellation for changed current inputs; preserve historical fits and calibrations.

- Reject malformed projects before replacing unsaved analysis; preserve unavailable
  history and the marked partial-load save guard when restoration is cancelled.

- Canonicalise released fit and correction state at persistence boundaries; retain
  incompatible historical constraints for inspection and explicit editing before refitting.

- Recompute incompatible scientific caches using an explicit computation revision,
  while preserving historical fits and their old or unknown execution attribution.

- Compare saved fits only on verified matching observations and preserve changed-data
  histories; suppress historical residuals against different or unknown current data.

- Keep scan derivatives for display/export, preserve saved identity, and fit original
  observations. Report period contrasts without inferred RF, geometry or field calibration.

- Retain validity and shared counting uncertainty in integrated scans, report
  unusable observations, and guard independent-error fits of dependent selections.

### Changed

- Expose owner-aware project source verification and explicit selected-input replacement
  through the API and `project-sources` CLI command.

- Retain effective reduction recipes through saved results, projects, scans, and
  exports, with nested local locators omitted from publishable recipe fields.

- Capture immutable effective reduction recipes on core results, retaining resolved
  grouping, timing, calibration, corrections, binning, and supported transform context.

- Use count-integral ordinary and RF scans across GUI/API/CLI, retaining the
  explicit time-bin mean, saved scan identity, and cancellable GUI construction.

- Clarify retained shared counting noise and independent-error assumptions in
  curve-merging documentation.

- Clarify finite-window Fourier amplitude limits, operation-specific normalisation
  and phase conventions, and the distinct spectral and rotating-frame workflows.

- Include shared real/imaginary noise in scalar FIR rotating-frame Magnitude
  errors, retaining the display filter and laboratory-frame fit inputs.

- Apply squared pulse-response gain to Fourier Power and its errors; omit
  gain-limited bins from spectrum consumers and retain quantity provenance.

- Require explicit valid finite-width pulse inputs and fixed supplied count-fit separation; remove separation estimation and ambiguous file-width inference.

- Correct the project documentation to describe preserved combination history
  and authored conditions when reconstruction is unavailable.

- Form G+R from pooled prepared counts with background once and common native
  support; retain independent G−R and require equal baselines for G+R rotation.
- GLE exports show a zoomable vector preview instead of opening the GLE editor;
  generation runs in the background, with cancellation and a PDF companion for EPS.

- Correct and align acquired constituents before mapped-period pooling, retaining
  their own exposure, timing, variance, and selected-set replay context.

- Clarify asymmetry scales, first-order counting errors, conditional calibration uncertainty,
  and matched-coordinate comparisons with other μSR programs.

- Keep captured histogram observations stable after caller edits to original
  sample, held-period, or reference arrays, preserving wizard cache and curve reconstruction.

- Both fit wizards merge reproducible histogram observations counts-first, preserving toolbar merges, crops, corrections, and reconstruction/cache identity. Curve-only and rotated inputs retain independent means.

- Expose scriptable counts-first replay of a selected run's reduction, sharing
  the histogram toolbar's period, correction, and calibrated-pair preparation.

- Honour authored bin merges without automatic spectral analysis; count fits retain
  the requested packing and report empty selections before unused corrections.

- Preserve canonical integer run IDs in saved wizard cache signatures.

- Indent nonuniform bin-width fields below the grouping binning selector to avoid horizontal scrolling.

- Select nearest whole-bin Variable/Constant error widths at actual left edges,
  retaining actual midpoint times, inclusive nonuniform tails, and count variance.

- Use shared TF calibration with optional beta, selected models, and safe Apply/Stop.
  Preserve full quick/projection context and historical values across project upgrades.
- Report zero or nonfinite coefficients as unusable calibration results.
- Retain each projection's balance through binning, Fourier input and re-reduction;
  honour explicit overrides, report current provenance and refresh affected caches.
- Discard incomplete vector calibration batches after failure or Stop.
- Fill calibration spinboxes and preview immediately, retaining method labels until manual edits.
- Replace calibration instructions with compact fit diagnostics and remove the beta-entry helper text.
- Label fixed-beta TF calibration values as fixed, including after reopening a project.
- Preserve failed documentation deployment artifacts briefly for deploy-only recovery.

### Added

- Capture acquisition content identities with fresh reads; retain historical expectations
  separately and provide cancellable core comparison of complete source files.

- Fixed supplied double-pulse TF alpha/beta count calibration through the GUI,
  workflow, CLI, and saved project records, with conditional nuisance errors.

- Explicit fixed double-pulse prediction for ordinary asymmetry fits, retained
  through model authoring, wizards, shared fits, and saved re-fits.

- Request shared TF alpha/beta, envelope selection, and quick calibration from the
  workflow API and CLI, retaining complete TF records through workdir replay.

- Preserve applied core TF calibration and model-selection records in projects,
  including shared covariance, effective constraints, source assumptions, and history.

- Add scriptable TF calibration selection across four envelopes by summed fit cost,
  retaining candidate fits/failures and enforcing explicit bounds on fixed parameters.

- Support deadtime-corrected TF alpha/beta calibration using retained count
  variances, with automatic objective selection and correction provenance.

- Share one core TF calibration fit for alpha-only (beta fixed at one) and joint
  alpha/beta, with full nuisance covariance, conditional errors, and cancellation.

### Documentation

- Distinguish reference-count subtraction from additive physical holder signals,
  with explicit percent/fraction units and bounded correction/error comparisons.

- Clarify deadtime Cal/Estimate sources, windows, conditional errors, and
  differences from pooled and transformed-regression calibration methods.

- Explain the count-based reduction pipeline with a flowchart and a guide to
  reviewed grouping, calibration-policy, timing, and loading comparisons.

- Explain WiMDA grouping and exclusion differences, and restore the Auto Phase
  screenshot required for documentation publication.
- Describe deadtime count-error conventions in Mantid and musrfit,
  including fixed-calibration assumptions and limits of the comparisons.

### Fixed

- Rotated vector errors include reused detector/reference counting noise and
  shared-background effects through display packing and single-component fit inputs.

- Preserve master condition labels and missing values in run arithmetic, with active constituent ranges; diagnose known correspondence/reuse conflicts without restricting file loading.

- Correct and align original acquired runs before weighted pooling, retaining
  their own correction facts, common observed support, and count-first replay.

- Preserve signed run weights and supplied counting variance in ordinary and period
  arithmetic; use retained Gaussian errors and reject weighted raw-Poisson fits.

- Retain acquired inputs and supplied count variances in period mappings, and
  allow red-only mappings through ordinary reduction and period selection.

- Gaussian histogram-asymmetry fits and wizard scores omit undefined and zero-variance ratios, report omissions, and retain full grids for counts-first binning.

- Preserve run and selected period identities in calibration results, and reject
  cached curves without the corresponding source-period counts.

- Reject invalid calibration identities before they can be applied or saved.

- Identify unsupported processed channels in TF calibration without implying
  that the selected fit objective is Poisson.

- Retain physical domains in TF parameter overrides and recognise processed
  channel labels held only in grouping before raw-Poisson calibration.

- Report joint count-fit degrees of freedom once per free parameter, evaluate
  full HESSE covariance, and seed free TF backgrounds away from the zero boundary.

- Diamagnetic and General quick alpha estimates return values without added
  bootstrap errors; General rejects rounding-only window contrast. Count-ratio
  uncertainty and saved calibration records are preserved. Explicit projection
  re-estimates clear obsolete errors when the new result has none.


- Explain unsupported reference subtraction in grouped/raw count fitting and
  count displays, showing actionable alternatives without an uncaught render error.

- Reject boolean reference exposures and coefficients instead of interpreting
  `true` as measured exposure or an authored scale of one.

- Add Automatic and Manual reference scaling, preserving authored coefficients and
  visibly assuming unity when measured exposure is unknown, separately from deadtime.

- Save current live reference timing in profiles and run overrides, including
  number-only selections, and honour cancellation during Fourier preparation.

- Reference subtraction keeps sample and reference timing independent in F/B and
  spectral preparation, checking compatible native grids without resampling.

- Require sample identity for resolved reference previews and retain canonical run
  identity through GUI, integral, and workflow reduction boundaries.

- Preserve reference source and acquired period across live inputs, disk caches, and
  reopened projects; reject ambiguous selections and identical-observation subtraction.

- Refresh cached count views and flag Fourier spectra after in-place histogram
  timing, native bin-width, or observed-length edits.

- Fit backgrounds on the late half of selected good data, retain exact explicit
  intervals, and allow range selection through API, CLI, and the grouping editor.

- Preserve unusable automatic tail observations and warn while leaving the whole
  result background-unsubtracted, retaining valid deadtime correction and provenance.
- Refresh grouped counts, errors and correction warnings after in-place source edits.
- Allow slow GitHub Pages deployments up to 20 minutes, within a bounded job.

- Stabilise Poisson tail-background fits across equivalent origins and count scales,
  retaining shared uncertainty; non-finite bin widths report a failed estimate.

- Keep residual-DT₀ fits usable while withholding calibration promotion after a
  skipped File correction; isolate cached reference runs sharing a source file.

- Limit grouped count fits and FFT/MaxEnt deadtime preparation to required observations,
  with atomic cohort fallback and source-bound sample/reference preparation.

- Limit F/B deadtime correction to required output and active background samples,
  so unused saturated observations or missing File coefficients do not block it.

- Keep acquired deadtimes separate from authored calibration through NeXus export
  and period mapping; mark spectra stale when reference calibration changes.

- Preserve optional file deadtimes and continue uncorrected with a warning when
  File coefficients are missing or incomplete; complete zero tables remain identities.

- Honour explicit microsecond/nanosecond NeXus-v2 deadtime units, so equivalent
  declarations give the same correction; preserve legacy and missing-unit behaviour.

- Load legacy LEM ROOT version-4 numeric calibration, preserving both stored
  decay banks, their identities, and file timing through shared reduction.

- Automatic timing requires a known strategy and each selected channel’s own
  estimate, preserves usable file timing, and records effective timing provenance.
- Period and detector-pair changes retain their own timing availability and exact
  origins without carrying another selection’s estimated calibration.

- Malformed saved manual windows reopen for repair; selected-period metadata and Good Events follow the reduced observations.

- Keep file-good selections on acquired bins through timing edits; resolve signed manual windows without silently clipping invalid requests.

- Unavailable file-good windows retain selected timing, and mapped-period detector bounds follow summed or retained histograms during profile resolution.

- NeXus physical good times select raw acquisition bins and retain their detector/period windows through regrouping, re-reduction, and project reopening.

- Load legacy LEM ROOT version-5 timing headers, retaining detector counts and
  calibration through the shared PSI reduction.

- NeXus loading preserves exact timing and recorded bins using declared resolution;
  secondary coordinates and unusable optional timing declarations do not block usable analysis.
- NeXus t0 conflicts preserve coherent detectors' exact timing, and period selection
  retains each period's calibration status; unusable t0 headers allow loading and search.

- Reject unusable grouped Fourier windows and retain raw data for empty file-good
  reductions; applied timing records use the selected exact reference.

- Align selected channels on common observed support, preserve their exact timing
  reference, and record fractional residuals; reject incompatible grids and malformed timing overrides.

- Failed explicit Auto-detect t0 searches make reductions unavailable while
  retaining raw data and settings for repair.

- Grouping edits retain automatic alpha policies and refresh selected-period
  inputs; failed automatic estimates and pending previews block Apply without replacing stored calibrations.

- Independent forward/backward reductions and calibrations reject shared channels
  after exclusions; saved requests remain editable and raw counts remain available.

- Detector groups reject invalid, repeated, or missing channel IDs; exclusions
  preserve raw counts and make empty groups explicitly unavailable.
- Partial exports with missing preset channels, including forward-ring-only HAL
  files using Per-octant, retain raw counts and require an explicit matching grouping.

- Deadtime-corrected error bars retain measured counting variance through
  grouping, background subtraction, binning, count fits, and grouped spectra.

- FFT and Burg spectra reject nonuniform, reversed, or undersized time grids,
  including F−B asymmetry with Variable or Constant error binning.

- All grouped FFT display modes preserve the reduction's good-time interval
  and exact t0 when staggered detector timing changes the alignment reference.

- ROOT and PSI headers convert declared time, field, and temperature units;
  invalid units and missing ROOT timing raise errors with file and field context.

- NeXus exports declare temperature, field, timing, and dead-time units so
  other readers can interpret the physical quantities without guessing.

- Toolbar **Bunch:** merges recorded output bins counts-first in every binning
  and G±R mode; saved projects keep recorded bins without multiplying them twice.

- CLI `reduce --rebin` merges counts before forming asymmetry, including period
  differences and shared-background errors; invalid binning raises an error.

- Scripted spectral-moment propagation includes normalization and peak motion
  in width, skewness, peak-field and asymmetry uncertainties.

- Nodal and anisotropic superconducting laws resolve Fermi-surface averages down
  to T/Tc = 0.005; density helpers choose resolution without `n_phi` or `n_theta`.

- Superconducting density laws use a nonsingular thermal integral with controlled
  quadrature error, correcting biases in the default s-wave curve and gap fits.

- Superconducting docs and component help distinguish second-moment widths from
  the `Gaussian` width when inferring penetration depth.

- Abragam and Keren stay accurate near zero fluctuation rate and weak field;
  negative or non-finite rates raise an error, and Keren is even in time.

- ALC **Fit peaks** and `integral-scan --baseline` report fitted-baseline
  uncertainty in peak positions, widths, and amplitudes.

- Scripted ALC baseline subtraction exposes correlated propagated errors, and
  `fit_scan_peaks` carries fitted-baseline uncertainty into peak inference.

- Wizard and role comparisons explain unavailable criteria; CLI screening prints
  `n/a`, and saved fits rank only with matching data and recorded objectives.

- Single, global and joint Gaussian fits reject invalid uncertainties with run
  and point context; Poisson fits reject negative, non-integer and corrected counts.

- Core wizard and role-search rankings exclude unavailable AICc without substituting
  AIC; series screening criteria use totals and unit-weight trends profile variance.

- Estimate/Cal fit the exact rational deadtime model with signed coefficients;
  count-fit promotion adds the fitted increment to the applied base table.

- Grouping previews label incomplete corrections and disable Apply; restored runs
  retain failed requests and block fits and exports until a successful apply.

- Final reduction and calibration reject unavailable deadtime or background
  corrections instead of returning an uncorrected spectrum as corrected.
- Reference-background deadtime correction uses the reference's own frame exposure.

- DT₀ count fits use the exact forward form of the reduction correction,
  accounting for unequal detector rates and the effective bunched bin width.

- Deadtime correction preserves finite signed coefficients and rejects singular
  corrections or invalid counts, bin widths and frame metadata with a clear error.

- Raw PSI/ROOT acquisition mismatches, invalid background windows, and Fourier
  reference runs that do not cover the sample raise an error.

- Background-subtracted error bars scale the background-estimate uncertainty with
  the number of merged bins and account for overlap with the estimation window.

- Mismatched count arrays and reversed or out-of-range good-bin windows raise an
  error instead of being truncated or replaced by the full range.

- Vortex-lattice fits retain numerical accuracy on long, uniformly sampled time axes.

- Gaussian and Kubo–Toyabe reference pages and component help distinguish the
  zero-field match σ = Δ from the transverse-field envelope σ = Δ/√2; fitted values are unchanged.
- Closing an untouched window no longer creates application-data folders;
  failed autosave writes and removal errors are logged without preventing close.
- Deferred memory cleanup is cancelled when its window is destroyed.
- PSI MDU loading retains longer histograms, pads shorter ones, and validates
  record bounds before allocating counts with bounded temporary read buffers.

### Removed

- The count-fit deadtime promotion “accumulate” toggle; promotion always uses the captured applied base.

- Empirical count-fit `deadtime_model` forms and their DT1/C2–C4 coefficients.

### Changed

- **Auto Phase** estimates each detector group's common phase through the sampled
  FFT response, preserves the measured spectrum on the percent scale, and refuses
  weak or unstable estimates with an explanation and conditional diagnostics.

- Grouping profiles expose one validated `binning: BinningSpec` for their base bins.

- Curve-only `rebin` and `MuonDataset.rebin` are named `merge_curve_bins`;
  raw-count reductions take an explicit `BinningSpec`.

- The superconducting kernel exposes `thermal_integral(gap_over_temperature)`
  in place of `energy_integral`; `rho_*` helpers no longer accept `n_energy`.

- `sigma_to_lambda_nm` and `lambda_nm_to_sigma_us` require an explicit `width=` convention.

- Saved fit summaries record their objective; count fits display Poisson deviance
  and suppress χ² verdicts for sparse or unrecorded expected counts.

- In-memory fit results require an explicit Gaussian or Poisson objective;
  Poisson engine calls take validated raw-count observations.

- Wizard caches record sample counts instead of redundant criteria and selected scores;
  project caches migrate and older work-directory entries must be regenerated.

- Grouped reduction results expose immutable `corrections` outcomes in place of
  `deadtime_applied` and `background_state`; CLI work directories require a new survey.

- The standalone deadtime correction requires an explicit `num_good_frames` value.

- Integral asymmetry and detailed alpha estimation accept `GroupCounts` with shared
  uncertainty components; reference-count subtraction returns a variance.

- The grouped-count API uses validated `ForwardBackwardCounts`; `binned_fb_asymmetry`
  accepts that value with its window, variances and time grid.

- Calculations share cited physical constants, using CODATA 2018, Stone’s 2019 fluorine moment,
  and Liu’s vacuum-muonium seed; inferred μ–F distances increase by about 0.014% at fixed coupling.

- **``recipe --run`` starts each line where the run shows it.** At the recipe's
  frequencies and rates, every precessing term's amplitude and phase (and a
  single background) are solved by linear least squares against the run, so a
  two-line test inside one FFT peak no longer collapses onto one line.
- **The CLI prints the numbers agents were working out by hand.** The survey's
  ``ZERO-FIELD HEADER`` gives the field each line implies; a ``trend`` step note
  gives the step, its percentage of the low level and each level's spread of values;
  ``trend`` prints each column's range under its table; ``reduce`` and
  ``integral-scan`` name runs reduced across a survey ``ALPHA STEP`` with one
  ``--alpha-from``.
- **``integral-scan`` keeps a broad line apart from a narrow one.** ``COMPARE``
  says when only one scan resolves a narrow line and the other's estimate is a
  broad feature, and the same-window refit prompt no longer fires for a scan
  whose converged fit already holds a broader line there.
- **Counts are printed as tallies, and ``audit`` checks them.** The envelope NOTE
  ends "in all, Exponential on 14 of 15 runs"; fit quality prints "poor 4 of 14
  (chi2_red 1.10–1.15)" with each verdict's range; ``fit-series`` tallies each
  flag ("spurious_reseeded 17 of 29") and says its ``reseeded`` list is only the
  runs a restart rescued. An "N of M" in a draft verifies only as a printed tally,
  so a recount by hand ("13 of 15") is listed.
- **``fit`` prints the spacing of each pair of adjacent lines** in a multi-line
  model, and ``audit`` reads "symmetric about it by about 0.12 MHz" and "a
  splitting of" as differences.
- **``fourier --correlation`` prints the separation of twin coupling peaks**, so a
  summary quotes both peaks and their printed separation rather than one value.
- **``trend`` names where a line appears or vanishes on cooling.** In a
  several-line model, a line whose amplitude switches on or off along a
  temperature scan gets a note bracketing its onset by where it leaves its warm
  level, rather than leaving the onset to a width step.
- **``audit`` catches hedged spreads and worded percentages.** "Stable to about
  200 G", "about three percent", "within about ten gauss", "29 AICc units behind" and
  "0.37 MHz apart" are listed unless printed (a phrase copied from the output, or a
  number word whose digits were printed, verifies); a hedged round
  number's trailing zeros no longer count as significant digits.

## [0.27.0] - 2026-10-21

### Added

- **Wizard fitting can share a host with other analyses.** ``--workers N``
  limits simultaneous fit workers; ``ASYMMETRY_WIZARD_WORKERS`` supplies its
  default. Numerical library thread limits remain separate.
- **Integral scans screen for local dip candidates independently of the chosen
  model.** Significant interior minima prompt local-window investigation even
  after a failed whole-scan recovery fit; candidates are not fitted resonances.
- **Integral-scan fit intervals can be overridden** with repeatable
  ``--bound NAME=LO:HI`` options, recorded with the fit. Widths remain positive;
  bound-limited resonance fits explain how to revisit the window and baseline.
- **``survey`` finds scans written only in the run notes or title.** A
  steering current or a degrader foil count stepped in each run's notes prints
  under ``NOTES SCANS:`` with the ``fit-series --order <name> --x RUN=V,…``
  command that fits it, is stored as ``notes_scans`` in ``survey.json``, and
  is listed by ``audit`` until a fit covers it.

### Changed

- Opening a project window is faster: the application stylesheet is applied
  once the window is built rather than during construction, so the first
  window builds about three times faster.

- **The packaged `asymmetry-analysis` skill is consolidated** from 1,948 to
  1,706 lines. It now gives one procedure for sending the final reply (copy
  the output of `asymmetry audit summary.md --prepare-reply` unchanged), states
  each caution once where it applies, and phrases rules drawn from single
  evaluation cases as general physics. `tools/harness.py structural` freezes
  its line count so later guidance replaces text rather than adding to it.

- Report audits retain parameter units for uncertainties, including dimensionless
  critical exponents. Trend diagnostics keep flagged adjacent temperatures visible,
  and survey guidance requires validation of extreme logger offsets before a
  calibration curve is interpreted thermally.

- Report audits distinguish an amplitude in percent asymmetry from a derived
  percentage of a total. General analysis guidance preserves successful wizard
  results despite stream warnings and completed Gaussian-width comparisons;
  final-review wording requires reply preparation after every edit.

- Trend endpoint comparisons retain the actual adjacent measurement before
  applying quality gates. Survey guidance distinguishes same-field muonium
  kinetics from field response and extracts sample labels from acquisition
  descriptions. Magnetic-response hints and explicitly selected superconducting
  workflows remain separate; report audits require explicit model-capability
  limitations, and final image review retires the first-turn control manifest.

- User-requested reduction binning rejects factors that would alias detected
  native spectral lines unless ``reduce --allow-aliasing`` asks to average a
  known fast line away. Reply preparation emits only the passed report body
  and fails with nonzero status when checks remain; the evaluation runner
  verifies these raw bytes without substituting a saved report. Acquisition
  identities, conditional coupling estimates and adjacent cold-end excesses
  receive explicit report checks and general skill guidance.

- Survey output names geometry evidence per scan and per run, distinguishing
  file stamps from measured precession and coil readbacks. General LF
  diagnostic guidance preserves observed decoupling when alignment metadata
  are incomplete. Integral-fit tables show scaled and raw errors together;
  CLI, skill and evaluation prompts share the final reply preparation step.

- Agent reports can use `audit --prepare-reply` to finalize terminal whitespace
  after checks pass; local scan candidates and co-added fit coverage are audited
  without suppressing honest failed-law descriptions. Generalized Redfield
  trends start on a physical positive-exponent domain with field-to-frequency
  seeds; evaluation plots share a writable project-local Matplotlib cache.

- **Integral scans identify their estimator.** The default count integral and
  the per-bin asymmetry mean are distinguished from green-minus-red period
  subtraction. Fourier output suggests a conditional radical correlation
  test when several lines lie above the applied-field Larmor frequency.
- **Agent evaluation artifacts retain their exact content.** Final replies
  and passed audit bodies preserve whitespace; review-image snapshots survive
  later replots at the original path. General skill guidance covers recovery
  of failed fits, completion of rate-law workflows and explicit CLI limits.

- **Report checks preserve quantity units and measurement coverage.** Named
  parameter units are checked against printed tables, illumination periods
  require paired time-spectrum fits, and mixed-instrument scans match each
  instrument's completed fits. Temperature trends retain failed endpoints for
  spectral inspection; summaries explain supplied composition coordinates.
- **Report audits check printed cross-condition comparisons.** Fitted-centre
  and width directions must appear in prose with their limitations; same-run
  stability notes do not imply a condition change. Passed reports include a
  final-line copy cue to help preserve the complete file list.
- **Agent summaries separate observations, candidate mechanisms and model
  parameters.** Missing microscopic models limit quantification without
  suppressing independently supported qualitative explanations; invalid fit
  quantities remain excluded from physical inference.
- **Integral-scan notes distinguish fit stability from condition changes.**
  Alternative windows of the same runs print ``STABILITY``; their agreement
  cannot be mistaken for agreement between separate temperature scans.
- **Integral-scan comparisons retain qualified fitted estimates.** Significant
  non-bound local fits print field/width directions even with incomplete
  flanks, explicitly distinguished from resolved lines; resolution gates stay
  unchanged.
- **Agent reports reconcile comparisons with their labelled fit rows.**
  Qualitative mechanisms remain separate from quantitative model limitations,
  and plain file paths simplify exact copying of the final audited report.
- **Resonance width searches allow partial flank coverage.** The default upper
  width bound is half the fitted span; resolved-line requirements remain
  unchanged. Inadequate coverage prompts a wider local Cubic check independently
  for each condition.
- **Bound-pinned resonance centres prompt window recovery** even when the fit
  has modest chi-squared. The report audit distinguishes a whole-background
  limitation from a definition of a local polynomial.
- **Trend diagnostics follow the measured parameter.** Nuisance bounds and
  large errors no longer hide precise amplitudes or widths from summaries and
  plots. Cold endpoint differences include combined errors; fitted linear
  coefficients retain their units. Work-directory schema 5 requires older
  reduced caches, surveys and series to be regenerated; any command, the audit
  included, says which to rerun instead of failing with a traceback.

- **Preliminary fits distinguish estimates from interpretations.** The agent
  CLI reports inconclusive envelope comparisons, directs TF scans to their
  frequency/phase observables, and explains how to qualify stable line centres
  and apparent rate coefficients without claiming a validated physical model.
- **Agent guidance distinguishes physical observables and controls.** Field
  scans distinguish integral polarisation recovery from rate decoupling;
  temperature trends keep reliable cold/next-temperature endpoints visible
  and name the KT width/dynamics comparison. Superconducting gap guidance
  requires a Gaussian-width series rather than relabelling an exponential rate.
- **Agent analysis preserves geometry, coupled-fit and report provenance.**
  An unresolved survey no longer revives a file's TF stamp in the wizard;
  high-field sweep points remain members, with a warning when internal-field
  precession makes an apparent TF match ambiguous. Repeated ZF/weak-field groups get a
  simultaneous-fit command and are checked by the summary audit. The wizard
  and time-domain fits print their actual time windows, and the Codex
  evaluation runner audits the final report after image review. Comparable
  simpler precession and distributed-relaxation recipes are offered for scan
  checks; model guidance distinguishes dense/dilute field distributions and
  dipolar coupling from fluctuation rates. Codex evals now default to GPT-6 Luna.
- **Commands that produce results end with the audit step.** ``fit``,
  ``fit-series``, ``fit-global``, ``trend``, ``integral-scan`` and ``fourier``
  close their text output with "write the summary to summary.md and run
  `asymmetry audit summary.md`", and ``audit`` no longer accepts a sentence in
  the summary in place of fitting a surveyed scan: a run counts once a fit was
  tried on it.
- **Alpha says what counts it was measured on.** ``reduce --alpha-from`` notes
  when its alpha was measured on deadtime-corrected or background-subtracted
  counts, which is why it differs from the survey's and ``alpha``'s raw-count
  value; the survey's candidate list and ``alpha`` say so too.
- **``trend`` prints the size of a held line's shift** with its error, beside
  the two end values.
- **``wizard`` names a harmonic as one.** A recommended component at twice a
  tesla-field line's frequency is called a harmonic, not a second line, with
  the ``fourier`` command that looks for the real second line beside it.
- **``fourier`` offers a two-line test for a tesla-field line** — the recipe
  and fit commands for two lines started either side of a peak near the
  applied field's Larmor frequency above 100 MHz — and says MaxEnt and
  multi-group field-distribution analysis are not available.
- **``integral-scan`` names TF stamps its own data contradict.** A run stamped
  TF at 1 kG or more whose integral asymmetry stays well away from zero —
  which a transverse field that strong cannot leave — is named as
  longitudinal, with the reason.
- **``integral-scan`` names repeated points** (a return pass) and whether each
  came back within three errors, and no longer announces a dip another stored
  scan in the work directory has already fitted.
- **``integral-scan`` compares one line across scans.** A windowed line that
  another stored scan also resolved near the same field prints a ``COMPARE``
  line with both centres and widths and which is broader and higher in field.
- **A poor whole-scan resonance fit prints its window commands** — one
  ``--xmin``/``--xmax`` refit per fitted line — rather than describing them.
- **``integral-scan`` calls a clean windowed line a resonance.** A line fitted
  inside ``--xmin``/``--xmax`` with data on both flanks, an amplitude five
  errors from zero and χ²ᵣ ≤ 4 prints ``RESONANCE: … report its centre and
  width``.
- **``survey`` names a composition series** in a scan that crosses samples:
  three or more samples at one setpoint, two or more named by a leading
  number, get a ready ``fit-series --order concentration --x`` command and the
  ``trend --model Linear`` that gives a rate constant.
- **``wizard`` sends a featureless screen to the scan's ends.** A
  ``no_significant_structure`` verdict on a run inside a surveyed scan prints
  the ``wizard`` commands for the scan's two ends: a recipe from the quiet end
  fits the scan only if its ends are featureless too.
- **``trend`` reads a decoupled relaxation as static fields.** When a series
  fitted in a longitudinal field (no Larmor line in the survey) has its rates
  collapse below a tenth of a zero-field series' width, at a field well above
  that width over γ_μ, reading either series notes that the zero-field
  relaxation is from static fields and that a rate pinned at zero there is the
  result, not a failed fit; ``audit`` holds a draft that does not say so.
- **``audit`` holds the reply when the draft leaves out what a command asked the
  summary to say**, quoting the printed line back: a held ``A_bg``, the deadtime
  used, why a long-range resonance fit is not a result, a return pass, the
  missing radical ALC model, a ``trend`` step, shift, frequency response, shape
  change or extremum, and A_μ = ν₁ + ν₂ for a quoted hyperfine coupling.
- **``audit`` holds the reply for advice not yet taken**: a fitted series no
  ``trend`` has read; a tesla-field line whose two-line test no fit has run;
  and a run the survey found no line in, whose only fits are precession models
  flagged as not describing it — with the relaxation-only commands to fit it
  (a two-line test counts only a fit with two frequencies within 2 %, not a
  line and its harmonic; only ``fit-series`` series need a ``trend``);
  and a dip an ``integral-scan`` fit announced that no fit holds. Every hold
  ends "do not reply yet"; a short scan of two or three runs is listed for the
  summary to account for, not held on, and a failed two-line fit is no test.
- **``fourier``'s note on two barely separated lines prints the two-line
  recipe** started at both peaks.
- **``integral-scan``'s fit table gives each field and coupling its unit** (G
  or MHz): a hyperfine coupling was quoted in gauss.
- **``survey``'s TEMPERATURE note separates a block the apparatus could reach**
  (a different measurement, never quoted at its setpoints) from an impossible
  reading (the sensor); the audit restates its hold when it also lists numbers;
  ``integral-scan``'s off-range note no longer only says to widen the window.
- **The skill's multi-group decline row** now says a many-group file is still
  analysed through its default pair; only the joint or angular step is out of
  scope (a Haiku run declined a whole 8-group HIFI folder).
- **A green-red (RF) ``integral-scan`` names ``RFResonanceMuP``** instead of
  saying no hyperfine model exists, and ``fit``'s two-line note says to compare
  χ², not χ²ᵣ, with the degrees of freedom that make a small χ²ᵣ drop large.
- **``fit`` and ``fit-series`` hold ``A_bg`` at 0 for a slow relaxation that
  ran off against it.** When a fit's amplitudes exceed the data, an amplitude
  and a free ``A_bg`` have opposite signs, and the relaxing term decays by less
  than half over the fitted window, the fit is repeated with ``A_bg`` held at 0
  and kept if it converges inside the data at a χ² cost under 25 χ²ᵣ. The
  result carries ``background_held`` and the command ends with a NOTE naming
  the held runs.
- **``fit`` notes a fitted pair of lines** within 2 % of each other: a split
  below the FFT resolution is still two lines to report when it lowers χ²ᵣ.
- **``audit`` names a correlation spectrum with no plain transform** of the
  same run: the two lines whose sum its peak is are in the plain FFT.
- **``audit`` prints the commands that fit each unfitted scan** — ``wizard``
  and ``fit-series`` (with ``--x`` for a notes scan), or ``integral-scan`` for
  a longitudinal field scan — rather than only naming it.
- **``survey`` lists each scan's runs**, in run order (``runs 29592-29721``),
  instead of the two runs at its axis ends, which read as a range that left
  runs out.
- **``reduce`` and ``integral-scan`` note deadtimes left off.** When the files
  carry per-detector deadtimes and the reduction leaves deadtime off, a NOTE
  says to pass ``--deadtime from_file`` before fitting further.
- **``trend`` offers a gap law for a vortex lattice**: when a held TF line falls
  below its warm frequency on cooling while its width grows, it prints the
  ``SC_SWave`` (then ``SC_DWave``) command for the width, if the sample is a
  superconductor.
- **Gap-law trend fits start at the data's Tc.** ``SC_*`` laws seed Tc where
  σ(T) settles at its normal-state level, and the width and amplitude from the
  two plateaus, instead of at 20 K, which could land on a false minimum.
- **``audit`` lists ratios written in words** ("five and a half times its
  error", "three times broader"), drifts ("drifted by about 3 K") and
  resolution-element counts, and, while a surveyed scan is unfitted, says not
  to reply yet.
- **``trend``'s held-line note no longer reads as "no order"**: a frequency
  that follows the applied field is not an order parameter, which says nothing
  for or against order; the two-line hint for a tesla-field line also names
  MaxEnt and multi-group analysis as beyond the CLI.
- **``trend`` names a change of relaxation shape** in a series fitted with
  differently shaped terms, when the relaxing amplitude moves from one shape to
  the other between the scan's ends.
- **Gap-law trend fits ask for a verdict.** ``trend --model SC_*`` asks
  whether the law describes σ(T), prints the ready ``SC_DWave`` comparison
  after ``SC_SWave``, and, when ``--xmax`` leaves fewer than two normal-state
  points to fix ``sigma_bg``, says so with the refit command.
- **``fit-series`` names the whole lineless end of a precession scan**, not
  just the runs after the last one the fit flagged, and prints the
  relaxation-only commands for all of it.

### Fixed

- **`integral-scan` names every dip a fit leaves out, not only the largest.**
  After a converged or failed resonance fit, each significant interior minimum
  that a local one-line fit confirms gets its own window and command ("the scan
  holds 2 more dips this fit does not include, in …"); previously only the
  seeder's next dip was named, so a smaller resolved line (corannulene's 7 kG
  line at 420 K) was never windowed. `audit` holds the reply on these dips too.

- **`asymmetry audit` lists a hedged step between two printed levels.** "The
  step is about 0.007" (or "jump") now counts as derived arithmetic, as "the
  shift is about …" already did, instead of matching an unrelated printed
  error within one unit of its last digit.

- **The fit wizard no longer prints a false ``AsymmetryScaleWarning``** ("seeds
  look fraction-scale") for its constant-only baseline and resolution probes on
  percent-scale data: a seeded curve flat across the window has no amplitude
  scale to mismatch.

- **`asymmetry audit` catches more arithmetic written into a summary.** A
  number after a change verb's "by" ("falls by about 0.03 MHz") or an
  agreement's "to" ("agree with the survey lines to about 0.02 MHz"), a number
  named as a comparison ("4 points better", "a 1.2–1.3 % spread", "a margin
  of 3.6"), a spread after a bare ``±``, "a factor of six", and a Δ-quantity no
  command printed verbatim (``ΔAICc 11``) are now listed; each had passed a
  clean audit in agent evaluations. Such a number still verifies when a command
  printed it verbatim to three or more significant digits (a run number, a
  grid field), ``×``, ``x`` and "times" count as one multiple sign, and
  ``4,200`` and ``3.2 × 10⁻⁸`` read as one number.
- **A Batch fit of a few cheap runs no longer waits on worker processes.**
  Every independent Batch fit (asymmetry or grouped) first started a pool of
  worker processes, each loading the fitting libraries from scratch, before it
  fitted anything. That start-up took seconds, and longer on a busy computer,
  so a two-run batch whose fits take a tenth of a second could take ten
  seconds or more. Runs are now fitted in Asymmetry's own process
  until their measured cost shows a pool would finish the rest sooner, so cheap
  batches start no processes and expensive ones still spread across cores.

## [0.26.0] - 2026-10-07

### Added

- **Vector-polarisation runs can be viewed and fitted in the rotating frame.**
  When the displayed projections include ``P_x`` and ``P_y``, a **Lab |
  Rotating** switch beside the projection chips rotates the transverse pair
  exactly into a frame turning at the RF generator's frequency about
  B₀ ∥ z, shown as ``P′_x`` and ``P′_y`` beside an unchanged ``P_z``. Every
  bin is rotated on its own with no filter, so display bunching after the
  rotation is valid and the rotated curves can be fitted. A frame bar above
  the plot holds the shared setup (**ν_RF** in MHz or G, which you type from
  the generator, the **B₁ ∥** axis, **φ_RF** and the rotation sense) and the
  selected run's baselines and gain, each marked as a default, an estimate or
  a value you typed. **Auto-detect…** estimates the sense, φ_RF, gain and
  baselines over the visible window and opens a review in which nothing
  changes until **Apply**. Each period of a two-period run keeps its own
  baselines, since on RF data red and green differ. ``P′_x`` and ``P′_y`` are
  fit targets on the Single and Batch tabs; a fit records the frame it was
  made in and is marked ⚠ "Fitted in a different rotating frame — re-run the
  fit to update it." once that frame changes. Frames are saved in the project
  (schema v26). See `docs/reference/rotating_frame_projection.rst`.

### Changed

- **A Batch draft follows the plot's fit target.** Clicking another subplot of
  a grouping with several projections now moves a draft's members to that
  projection; before, the draft kept fitting the projection it was created
  on. A recorded series keeps its own projection.

### Fixed

- **A combined run reopens under its saved run number, with its fits.**
  Combined runs used to be rebuilt as −1, −2, … on load, so one saved after
  another combination was separated came back under a different number and
  dropped out of its series, its data group, its trend and its per-run panel
  settings. Each combined run now keeps the number it was saved under, and its
  saved single fits are kept in the project (they were not saved before). A
  combined run that cannot be rebuilt takes its per-run results with it rather
  than leaving them to attach to the next combination.
- **New Project starts with no series or joint fits.** In single-window mode,
  **New Project** kept the previous project's fit series and joint fits, which
  are keyed by run number, so they reappeared against the next project's runs.

## [0.25.0] - 2026-10-06

### Added

- **Groups can be typed into the Grouping window's table.** Double-click a
  **Name** or **Detector Indices (1-based)** cell to rename a group or retype
  its detectors as ids and ranges, such as ``1-16, 33``. A list that is empty,
  unreadable or names a detector the run does not have leaves the group as it
  was, and the cell turns red with the reason in its tooltip. Before, these
  cells took typing but the edit was silently dropped. See
  `docs/reference/detector_grouping.rst` § "Editing groups in the Grouping
  table".
- **Runs from instruments Asymmetry does not know get a generic layout.** The
  Detector Layout editor shows a ring of the run's own detectors, listed as
  **Generic (N detectors)**, and the **Preset** dropdown reads **No presets for
  this instrument**. **Generic (N detectors)** can also be chosen for any run
  whose instrument was misdetected. See § "Instruments without a layout".

### Fixed

- **An unknown instrument is no longer drawn as HiFi.** A run from an
  instrument with no registered layout was shown HiFi's 64-detector drawing and
  offered HiFi's presets, which reference detectors the run does not have.
  Groups saved that way in earlier projects are kept as they are.
- **Switching instrument in the Grouping window switches its drawing and
  presets.** With runs from two instruments loaded, the window kept showing the
  first instrument's Detector Layout drawing and Preset list after switching to
  the other.
- **The Detector Layout editor's OK needs at least two groups with detectors.**
  Switching instrument in the editor clears the groups, and pressing **OK**
  straight away left the Grouping window with no forward or backward group, and
  could crash it.

### Changed

- **The Grouping window's Preset dropdown shows the current preset.** It used
  to show the instrument's first preset whatever was applied, with a separate
  "Preset: <name>" label beside it. The dropdown now shows the applied preset,
  or **Custom** once the groups or the forward/backward pair are edited by
  hand, and the label is gone. Swapping forward and backward now switches it to
  **Custom** straight away.

## [0.24.0] - 2026-10-05

### Added

- **The Single tab keeps every distinct fit of a run, and compares them.** A
  **Saved fits** row above **Model** names the run's open fit
  (``<model> · <window>``). Re-running the same function, window, fixed values,
  links and ties replaces it; anything else saves a new fit beside it, and a
  line under the name says which the next **Fit** will do. Click the name to
  open another fit (its function, table, results and window come back);
  **New fit** keeps the open fit and saves the next one beside it even when
  nothing changed; **Rename…** and **Delete…** act on the open fit. Each saved
  fit that is not open is listed in the plot's **Fits** menu as
  ``Single fit ·`` *name* for overlaying. **Compare…** opens **Compare saved
  fits**: the fits ranked by AICc (or AIC/BIC) with a Δ bar and evidence
  weight, only against fits over the same window and points, with A against
  B, normalised residuals and an A-vs-B parameter table, and **Open A in the
  Single tab**. **Analysis ▸ Export fit report…** lists every saved fit by
  name. Project files move to schema version 25; a fit saved by an earlier
  version becomes its run's only saved fit. See
  `docs/reference/gui_usage.rst` § "Saving and comparing single fits".
- **Overlaying runs from vector and single-pair groupings puts each run on
  the projections it measures.** The projection chips show every
  projection the overlaid runs declare; an EMU **Longitudinal** run sits on
  the ``P_z`` subplot only (a GPS **Longitudinal** run on the WEP ``FB``
  subplot), and each run keeps one colour across subplots. Previously the chip
  bar disappeared whenever the overlaid runs' groupings differed. Each grouping
  profile also remembers its own chip selection (saved with the project and
  kept across a rename), so
  returning from a single-pair run to a vector run brings back the projections
  that profile last showed instead of only one. See
  `docs/reference/vector_polarization.rst` § "Display in the main plot" and
  § "Runs from different groupings".

### Fixed

- **A run moved off a vector grouping no longer keeps its projections.**
  Assigning a run to a single-pair profile (or resolving one onto it) left the
  old ``P_x``/``P_y``/``P_z`` projections and active axis on the run, so a
  plain forward/backward run could still offer projection chips and key its
  fits and fit overlays to ``P_z``.
- **On macOS the menu bar follows the active project tab.** The menu bar
  stayed on the most recently opened tab whatever tab was showing, so a menu
  command acted on that project. Closing that tab left the menu bar with no
  working menus.

### Changed

- **The plot toolbar fits a 13-inch display, including in vector mode.**
  **Pan** and **Zoom** are now icon buttons (name in the tooltip), and the
  waterfall Δ field appears only while **Waterfall** is on. The projection
  chips no longer widen the plot: when space runs short they show short names
  (``T–B``, ``F–B``, ``L–R``) and then fold into one button that summarises the
  selection (``T–B ▾``, ``2 of 3 ▾``, ``All 3 ▾``) and opens a menu of
  projections. With transverse-field projections and a **Fits · 2** button on
  screen, the plot panel's minimum width drops from 837 px to 580 px. See
  `docs/reference/vector_polarization.rst` § "Display in the main plot".

## [0.23.0] - 2026-10-03

### Changed

- **The Global Fit Wizard now recommends the fit whose parameters trend best
  among those that fit adequately.** For every candidate model that fits about
  as well as the best one, it shares the background, then the amplitudes, then
  one further parameter at a time, and keeps a parameter shared only while the
  fit stays adequate: χ²ᵣ may rise by no more than two of its own standard
  deviations, √(2/ν), for the series and for every run. Isolated runs whose
  asymmetry stands apart keep their own amplitude and are listed, and a block
  of runs at one end of the series through which the amplitude cannot be shared
  is reported as possible missing asymmetry, or an amplitude that really
  changes. A run with structured residuals no longer leaves the wizard with
  nothing to recommend; the summary names it, in one sentence per finding with
  run lists given as ranges.
  The previous ranking, the best information criterion over the Global/Local
  role search, remains as the statistical objective:
  `build_global_fit_wizard_recommendation(..., objective=SelectionObjective.STATISTICAL)`.
  The Compare step's **Parameter roles for A** table no longer shows the **TV**
  and **Roughness** columns, and a parameter that "changes abruptly" along the
  series is no longer a warning. Project files move to schema version 24;
  recommendations stored by an earlier version load as statistical ones.
- **The Global Fit Wizard's Scope step chooses what to recommend, and its
  Compare step shows the sharing ladders.** A **Recommend** switch offers
  **Best for trending** (the default) and **Best statistical fit**. Changing
  it keeps the screening; fits optimised for the other objective read stale
  until the shortlist, or the phases, are optimised again. Under **Best for
  trending** Compare lists each model's sharing ladder: one rung in view per
  model, the others behind a toggle ("▸ 4 other rungs"). Each rung shows its
  **Cost** in standard deviations of χ²ᵣ against the 2σ tolerance, the
  **Trend** quality of its worst local parameter, a mark (``Recommended``,
  ``Pre-selected``, ``Costs too much``, ``Fit failed``) and the ladder's
  findings, each with a sentence on hover: exempt runs, an end block the
  amplitude could not be shared through, a pattern that is hard to justify,
  passes that disagree, and a model outside the 3 % band. A rung that costs
  too much can still be picked. Under the list, a strip plots every local
  parameter of A (and B) against the series axis with its trend quality; hover
  a plot for the three factors behind the number. **Details** gives the rung's
  χ²ᵣ against the all-local fits and every run's own cost. The **Phases**
  step shows each phase's rung the same way and traces the local parameters
  across the boundaries. **Best statistical fit** keeps the role splits, the
  evidence weights and the role tables as they were.
- **Applying a rung that exempts runs leaves those runs out of the coupled
  series.** They stay in the data group and appear unticked in the Batch
  tab's member list; the Apply step and the tab's results card say which runs
  were left out and why. A rung that shares one total amplitude is applied as
  the grouped model, with the total Global and the fractions Local. Applying
  phases now seeds each phase's series from that phase's own first run.
- **The fit wizards' slow tag now comes from fit times measured on your
  computer.** Before, a model was slow when the registry declared it
  expensive per call, which ranked models badly: dynamic Gaussian KT is cheap
  to evaluate but slow to fit. Both wizards now time every candidate fit. After
  each analysis, Asymmetry keeps each model's fit time per 1000 points in
  `fit_times.json` in its application data folder (the last nine analyses; the
  estimate is their median). A model is **slow** when its screening fits are
  expected to take more than 5 s per run at the selected runs' length. The
  details panel's **Fitting cost** shows the estimate, for example "Slow — ≈ 12
  s per run on this computer" or "Quick — ≈ 0.4 s per run on this computer".
  A model not yet timed keeps its declared cost ("Slow (not yet timed on this
  computer)" or "Quick"). **Leave out slow models** leaves out exactly the
  models tagged slow. The timings never enter a project file. The command-line
  screen is unchanged: it never leaves slow models out.
- **The Global Fit Wizard is a five-step stepper: Scope → Screen → Compare →
  Phases → Apply.** It replaces the Setup, Running and Result pages. Each step
  shows its state (done, current, ready, stale, running or skipped) and a
  one-line summary, and done, stale, ready and running steps are clickable.
  An analysis shows its progress inside the step it feeds, with **Cancel**,
  and collapses to a **Run log** when it finishes. A scope edit marks Screen,
  Compare and Phases stale but keeps their results viewable. **Screen** is a
  family leaderboard: a Δ bar from the best family, one χ²ᵣ cell per run
  graded good (≤ 1.5), fair (≤ 5) or poor, a preview of the selected family's
  fits with residual strips, and a shortlist pre-ticked with the families
  within Δ ≤ 10 of the best (at most three) for **Optimise N families →**.
  **Compare** groups the optimised Global/Local splits by model, each with an
  evidence weight, a Pass/Warn gate, and flags naming the runs where a
  parameter is "at lower bound", "at upper bound", "not finite" or "poorly
  determined". Click a split to make it A and **Pin as B** to overlay another
  dashed, with per-run residual strips, an A-vs-B parameter table that marks a
  shared global which "differs by kσ", and a trend of the parameter you pick.
  **Phases** holds the Transitions card and is skipped when no transition is
  found. **Apply** reviews the model, the parameter roles, the starting values
  and the warnings before **Apply to the global fit tab** (or **Apply
  phases**). The answer card and its alternative chips, the screening
  shortlist and optimised-fits tables, **← Back to setup** / **View
  results →**, and the result decision trail are gone; the raw tables and the
  role diagnostics now sit under each step's collapsed **Details**. See
  `docs/reference/global_fit_wizard.rst` § "The guided journey".
- **The Fit Wizard's result has a Compare candidates section.** The answer
  card stays the verdict (headline, confidence, fit and **Apply this fit**)
  but loses its alternative chips. Below it, the Global Fit Wizard's comparison
  panel lists every candidate best first ("Candidates · ΔAICc from best"),
  including the baselines and disqualified candidates, each with a Δ bar, an
  evidence weight, a Pass/Warn gate and parameter flags. Click a candidate to
  make it A: the card draws A and **Apply this fit** applies it. **Pin as B**
  overlays another dashed, with a normalised-residual strip and an A-vs-B
  parameter table, and **Apply A to the fit panel** applies A from the
  section. A candidate the analysis did not draw has its curve built in the
  background the first time you pick it. Selecting a row in the trail's
  comparison table also makes it A. See `docs/reference/fit_wizard.rst`
  § "Comparing candidates and applying a fit".

### Fixed

- **A parameter's role no longer depends on how its name is spelled.** Each
  fit component now declares what its parameters measure, and seeding, the
  individual-groups fit and the Global Fit Wizard read that declaration.
  Before, any name starting with `A_` counted as an amplitude: the
  individual-groups fit hid the muonium hyperfine coupling `A_hf` and the
  Lorentzian Kubo-Toyabe width `a_L` and held them fixed at 1. Both are now
  shown and fitted. In the Global Fit Wizard, static widths (`Delta`, `a_L`),
  shape parameters (`beta`) and phases are no longer treated as rates when
  the role search decides which parameter to make Local first. User functions
  can declare `param_kinds` in `register_component`.

- **The Fit Wizard fits the dynamic and Gaussian-broadened Kubo-Toyabe models
  to a run in a longitudinal field.** Dynamic GKT + Constant,
  Gaussian-broadened KT + Constant and Dynamic Lorentzian KT + Constant gave
  the decoupled polarisation to the constant: a decoupling field lifts the
  Kubo-Toyabe tail toward the full asymmetry, and a background bound then held
  each fit away from the true split. When the run records a longitudinal
  field, the wizard now starts the Kubo-Toyabe term at the full initial
  asymmetry and the constant at zero, as Longitudinal-field KT + Constant has
  since 0.22.0; in zero field every Kubo-Toyabe model starts from its 1/3
  tail. On a decoupling series the Global Fit Wizard, which starts from these
  per-run fits, now recommends Dynamic GKT + Constant with Δ shared and B_L
  per run, where it recommended nothing before.
- **Global and joint fits now optimise the dynamic Kubo-Toyabe parameters.**
  The Global Fit Wizard's role search and the joint fit left Δ (or a_L), ν and
  B_L of Dynamic GKT and Dynamic Lorentzian KT, and a_L and B_L of the static
  Lorentzian KT in a longitudinal field, at their starting values with no
  uncertainty, and still reported a successful fit. These models are solved on
  a cached grid whose key rounded the parameters to six decimal places, so the
  solver's finite-difference steps (about 10⁻⁸ of the value) returned the same
  curve. The caches are now keyed on the exact values, as are those of the
  F–μ–F geometries and the vortex-lattice line shape, whose derivatives the
  same rounding made up to a few percent wrong. Minuit fits of these models
  reach the same minimum as before; their uncertainties can change slightly.
  Wizard recommendations for series fitted with these models can change,
  because their candidates are now scored at fitted values.

## [0.22.0] - 2026-09-30

### Added

- **`asymmetry audit` lists the scans no fit covered.** Before checking the draft's
  numbers it names every scan in the stored survey with runs that no `fit-series`,
  `fit-global` or `integral-scan` fitted, with those runs — a TF scan used only for
  alpha (with the commands that fit it), or the far side of a transition — so a
  summary cannot silently leave a measurement out.
- **`asymmetry survey` names the detector pair that precesses.** When no run precesses
  on the files' own pair, the survey tries the others on the first silent run in a field
  and prints `PAIR:` with the one across the field — on a PSI GPS transverse-field run,
  `Up/Down` — and the `--pair` to pass on.
- **`asymmetry survey` names repeat sets to co-add.** Consecutive runs of one sample
  at one condition and set-up print as `REPEATS:` with the `reduce --coadd` command
  (a run note naming a scan prints `UNRECORDED SCAN:` instead); a scan of two-period
  runs says so and names `integral-scan --period green-red`; runs of different bin
  widths or period counts never share a scan.
- **`asymmetry trend` places a step and names two instrument effects.** A width or rate
  that steps is bracketed by where it leaves each end's level; a phase linear in field
  is named a t0 offset (with the implied Δt and the `--t0-offset` to test); an amplitude
  falling as its frequency rises is named the instrument's frequency response; a held
  high-field line gets a ready two-line recipe; `fourier` notes two peaks within two
  resolution elements, names lines detected outside a `--fmin/--fmax` band, and states
  that a correlation peak is A_μ = ν₁ + ν₂. Trend readings leave out bound-pinned,
  reseeded and over-amplitude rows.
- **`integral-scan` prints each fitted parameter with its error**, `fixed` for a held one
  and `(at bound)` for one pinned on a bound, instead of the values alone.

### Changed

- **Both fit wizards choose their models with a model family picker.** It
  replaces the preset menu and component tree in the Fit Wizard and the Global
  Fit Wizard. A **Field direction** row asks for the geometry when the files
  record none (every geometry is screened until you answer); optional
  **Looking for** chips combine, so LF dynamics and muonium can be screened
  together; each family card shows its models under readable names with a
  **slow** tag, and lists the models that do not apply to these runs; a
  details panel says what a model is for and why it is in or out; the footer
  counts the models to screen and offers **Leave out slow models**. The
  direction answer is saved on the runs that record none, kept in the project,
  and never overrides a direction a file records; an LF answer lets the wizard
  hold B_L at the recorded field. The single-run wizard now shows the picker
  open on its Welcome page, above **Analyze**. See
  `docs/reference/fit_wizard.rst` § "Choosing which models to screen".
- **`asymmetry wizard --scope` names physics only.** The names are unchanged,
  but each now chooses the physics to look for and never the geometry, which
  comes from the run or `--geometry`: `--scope lf-dynamics` on a zero-field run
  now screens zero-field dynamics instead of forcing LF models.
- **Project schema bumped to v23: saved wizard scopes are physics sets.** A
  cached wizard result's scope was a preset that fixed both a geometry and the
  physics; on open it is rewritten to the preset's physics classes, with its
  include and exclude lists kept, so cached results still reopen. A dataset's
  `metadata_overrides` may also carry the field direction you answered
  (`field_direction`, with `field_direction_source: "user"`); an older project
  simply has none. See `docs/reference/project_files.rst` § "Wizard cache state".
- **`fit-series` starts a line at each run's own field along a field scan.** A recipe
  frequency at the Larmor value of the field it was seeded at (now recorded in the
  recipe) is scaled by each run's field rather than
  carried from the neighbouring run, which belongs to another field; lines away from the
  Larmor frequency, and scans at one field, chain as before.
- **Clearer notes on a series' trend.** The envelope note names motional narrowing only
  for a Gaussian on the cold side (an exponential there is a skewed distribution, such
  as a vortex lattice beside a background line), and `trend` names a line held near the
  applied field that still moves by many errors (a Knight or diamagnetic shift).
- **The Grouping window opens on the current run's profile.** When the current
  run is assigned to a profile other than the ★ default, the window now edits
  that profile. Before, it always opened on the default, which showed another
  profile's settings next to the selected run.

### Fixed

- **The Global Fit Wizard no longer strands you on its results.** A **← Back to setup**
  button on the Result page returns to Setup to change the scope, ranking metric or
  parameter expectations and screen again, with **View results →** to go back; a
  cancelled or failed re-screen lands on Setup instead of on emptied result tables, and
  re-ranking by a new metric on Setup stays there.
- **Picking an alternative in the Global Fit Wizard redraws the answer card.** Choosing
  another optimised candidate (a card chip or an optimised-table row) now redraws the
  overlaid fits and the local-parameter trend, and the card's button — now **Apply this
  fit** — applies the candidate it is drawing rather than always the recommended one.
- **`fit-series` and `fit-global` skip run numbers the folder does not hold**, as
  `reduce` does, instead of asking for them to be reduced.
- **`--alpha-from` a single-period calibration run works with `--period`** — the
  detector balance is the same in every period — instead of refusing the red/green scan.
- **`asymmetry info` on a file no loader reads** prints the error, not a traceback.
- **`integral-scan` points at what a poor fit left out.** A converged resonance fit at
  χ²ᵣ above 2 names the window of a further dip (checked by fitting a line there) or
  the background as the cause; an LCR fit notes that no radical ALC/hyperfine model
  exists; `--json` keeps every NOTE and Next line under `notes`.
- **A mistyped data folder is named as missing**, with the folder the work directory
  holds, before any work-directory binding error.
- **A failed field-scan fit says why** — the minimiser's reasons and any parameter at
  a bound — and suggests one resonance per `--xmin/--xmax` window from the scan's dips;
  `integral-scan` on two-period runs without `--period` notes that it summed them.
- **A series fit keeps a line away from the applied field's Larmor frequency.** Since
  0.21.0 every `fit-series` and `fit-global` run restarted `frequency` at γ_μB/2π,
  overwriting the recipe's line; a critical-field line in a type-I superconductor or
  a muonium line in weak TF was then lost on every run. The Larmor value now only
  starts a fresh recipe (`recipe --run`); the recipe's or the neighbouring run's
  frequency is kept along a series.
- **Deadtime "From file" is saved with the grouping profile.** Applying the
  Grouping window with deadtime set to **From file** stored the profile's deadtime
  as off. The runs were corrected until the project was reopened, but the window
  then showed **Off**, and a reload or a later Apply turned the correction off.
  Profiles saved with this bug still say off: set **From file** again and Apply.
  The same fix applies to older projects, from before grouping profiles, that
  used file deadtime. Their profile is now created with **From file** when they
  are opened.
- **The Global Fit Wizard recommends Longitudinal-field KT + Constant on a
  decoupling series again.** Since 0.18.0 it recommended nothing on an LF
  decoupling series: each run's LF-KT fit gave the decoupled polarisation to the
  constant instead of the Kubo-Toyabe term, and a background bound then held
  every fit away from the true one. The wizard now starts the Kubo-Toyabe term at
  the full initial asymmetry, so each run's fit finds the Δ, B_L and background
  the data carry, and the series answer can again share Δ with B_L local to each
  run. The single-run Fit Wizard's LF-KT fit of a run in a field is fixed too.

## [0.21.0] - 2026-09-28

### Added

- **The joint-fit window shows each series' fit range.** The Series table has a new
  **Fit range** column. Each member is fitted over its own range, set on the Batch tab, so
  two members can cover different windows. A series recorded without a range reads
  "Plot's fit range".
- **`integral-scan` fits several resonances at once, and inside a window.** Each
  `LorentzianLCR`/`GaussianLCR` component of a field-scan model now starts on its
  own resonance — found in turn against a straight baseline, and only where the
  excursion falls to half height on both sides inside the scan, so a background
  curving away at one end is never taken for one — and each is held inside the
  scan with a width between a thousandth and a quarter of it. `Quadratic` gets
  the data seed the other polynomial backgrounds had (it started at a slope of 1).
  `--xmin`/`--xmax` fit one window of the scan axis; a window with no more points
  than free parameters is refused; and a fit that does not converge is reported
  with `FAILED` and the parameters it ended on, the scan kept. On the WiMDA
  school's benzene ALC scans two resonances on a cubic background now fit
  (solid: 19490 and 21467 G; liquid o-p: 28945 and 29539 G).
- **`integral-scan --period green-red` differences each period's own integral.**
  A point is the green period's integral asymmetry less the red one's, formed from
  each period's counts under the reduction options, with the errors added in
  quadrature — the differential ALC of an interleaved red/green scan, and an RF
  scan no longer needs a time window to beat late-time noise.
- **`survey` splits a folder's field scans the way an ALC campaign runs them.** A
  field scan's members share the run note and period count (each scan is listed
  with its note); a minority of runs precessing at their Larmor frequency — the
  transverse calibrations beside a longitudinal scan — are left out of it; and a
  field re-measured after the cryostat visited another temperature starts a
  repeat of the scan. Interleaved offset passes, return sweeps and scans measured
  alternately at two temperatures stay whole. A temperature scan that is only a
  cross-section of a grid of longer field scans is counted, not listed.

- **The agent CLI reduces with any detector pair, a background, t0 and t_good
  offsets, and the green − red period difference.** `reduce`, `alpha` and
  `integral-scan` share one set of reduction options: `--pair FWD/BWD` names the
  forward and backward groups by name or id (`--pair Up/Down` reaches the
  transverse signal of a PSI GPS file, whose default pair is Back/Forw);
  `--background tail_fit|range[:FIRST:LAST]` subtracts a background, and a
  background that cannot be subtracted is an error rather than a silently
  unsubtracted spectrum; `--t0-offset` and `--t-good-offset` are the grouping
  window's Manual t0 and t_good offset modes in bins; and `--period green-red`
  reduces each period of a two-period run on its own and takes the difference.
  `--alpha-from` now estimates alpha under the same options, so it balances the
  spectra it is applied to — with `--deadtime from_file` that changes the
  estimate slightly from before, when the calibration run was always balanced
  without deadtime. `integral-scan --period green-red --model RFResonanceMuP`
  fits an RF-resonance scan (the WiMDA school's benzene DEVA data gives
  A_μ ≈ 514.8 MHz and A_p ≈ 126.0 MHz), `integral-scan --deadtime from_file`
  corrects an ISIS ALC or repolarisation scan, `survey --pair` measures
  precession on the named groups, and `info` lists a file's groups and its
  default pair. The work-directory schema moves to 3, so earlier reductions are
  reduced again.
- **Integral scans take deadtime and the grouping's t0 exactly as the
  time-domain reduction does.** An integral-asymmetry (ALC) point is now formed
  from counts corrected by the reduction's own correction stage, so a run whose
  grouping applies deadtime gives a deadtime-corrected integral in the GUI's
  integral scan as well as the CLI's. Background subtraction is still not
  applied to integrals.
- **`RFResonanceMuP` seeds its dip depths, widths and background from the data
  wherever it is fitted**, through the same per-component estimator the other
  field-scan models use, so the GUI's RF fit and a scripted one start alike.

- **The grouping window's live preview gains a `Counts` view, and the `Asymmetry`
  view is redrawn to be legible.** An `Asymmetry | Counts` control at the left of
  the compare pager switches the shared preview pane between the reduced
  asymmetry (as before) and the corrected forward/backward group spectra over the
  full histogram on a log axis, with t0, the good window's edges and the
  subtracted background level ruled and labelled (e.g. `t0 · bin 100 (from
  file)`, `good window: t_good offset 3 bins`, `background level · F 7119.0 / B
  7168.3 counts per bin (tail fit)`) — the count-domain settings finally have a
  picture, and switching views is a redraw, never a recompute. In both views the
  solid curve is now a line with a ±σ band above 400 drawn points (markers with
  error bars below), and a stage's compare ghost is drawn as a second line just beneath it
  and named by a fixed corner caption (`as reduced · α = 1.080` over
  `α = 1`), rather than hidden under a cloud of markers and named by a label
  that could overlap the data. Colour says which curve has the
  correction: while a stage's compare is focused, the as-reduced curve takes
  that stage's identity colour — the one its pipeline chip and correction card
  wear — and the ghost is grey. The residual baseline for
  the α compare, `⟨A⟩`, is now drawn as a dashed line on the plot rather than
  only quoted in the status strip, which itself leads with `PREVIEW` and the
  selected run, then the forward/backward groups, binning, window and active
  corrections. See `docs/reference/detector_grouping.rst` § "Comparing a
  correction's effect" and § "Counts view".
- **The grouping window's `t_good Offset` row gains a `From file`/`Manual`
  selector, mirroring the t0 row, and together with `Last Good Bin` it now
  governs where each run's analysed window starts and ends.** `From file`
  (the default) re-derives each run's own file window for the profile's
  analysis groups, exactly as before. `Manual` makes both spins editable
  and stores **both ends as signed bin offsets from each run's own
  effective t0** (WiMDA's `toff`/`tgoodend` alongside `tzero`), so one
  profile gives every run the same window relative to its own t0 and the
  window rides along a Manual or Auto-detect t0 shift automatically. A
  read-only line beneath the pair always shows the offset in time (e.g.
  `≈ 0.112 µs after t0`) and, in Manual, the file's own values alongside
  it. See `docs/reference/detector_grouping.rst` § "Good-window modes".
- **Joint fits couple several already-recorded series — even ones fitted with
  different models — by holding named parameters equal across them**, for a
  sample that needs two fit functions across a phase transition (an
  oscillating model in the ordered phase, a relaxing one above it) while some
  quantities — the initial asymmetry, the background, alpha, a phase — are the
  same physical thing in both. `Analysis ▸ New joint fit…` opens an undocked
  window: tick two or more eligible series (a run may belong to only one
  member; an overlapping, detector-group, or model-less series is disabled
  with the reason on its tooltip), tick which of their **Global** parameters
  are the same quantity — `Suggest` proposes an exact tier (same name, same
  unit, occurring once per model) ticked and a candidate tier (same base name
  or component type) unticked — and `Run joint fit`. Results write onto the
  member series in place; the joint fit itself is a named, persisted record
  (`Analysis ▸ Joint fits`) with runtime-computed staleness (a member re-run
  solo, deleted, or itself stale) and a `Refit` action, and `Delete joint
  fit…` removes the record while keeping every member's results. The
  Parameters panel groups a joint fit's members into their own chip-rail
  section (its tooltip lists every member's full name); a shared parameter
  is still, in every member, a Global one — no chip, no card — and the
  panel's existing "held constant" hint names which joint fit it is shared
  across. The window's own default label is built from each member's short
  name (its own label, else its data group's name, else its model label),
  falling back to that member's full name on a collision, so it reads as
  `Joint: Ordered + Paramagnetic` rather than each member's full
  `<model> · <fit-range>` fallback. Scriptable via `fit_joint` and
  `suggest_shared_parameters` (`asymmetry.core.fitting`). See
  `docs/reference/joint_fit.rst`.
- **The grouping window's t0 row always shows what Asymmetry's own search finds
  beside the file value, and warns when they disagree — in every mode, not just
  when actively searching.** A read-only line under the t0 row reads `File: bin
  N · Detected: bin M (strategy, spread S) · Δ ±d`, followed by a warning when
  the two diverge by more than a per-source tolerance (2 bins continuous, 3
  pulsed, calibrated from a 1,245-file ISIS header survey), when a single
  detector disagrees with its own file t0, when the per-detector spread looks
  like the wrong search strategy, or when the file's header t0 is missing or
  outside the run. A warning never blocks Apply; it is also echoed to the
  analysis log, and the run info window shows where each run's t0 came from. See
  `docs/reference/data_reduction/t0_search.rst`.
- **The t0 verdict also checks the good window against the detected time-zero.**
  *First good bin G is at or before the detected t0 (bin D)* fires when the
  analysis window opens on the muon arrival, so the prompt peak sits inside the
  fitted asymmetry — which reads as a spuriously large early-time asymmetry
  rather than as an error. At a pulsed source, *First good bin G is inside the
  muon pulse (peak at bin P)* additionally catches a window that clears the
  pulse centre but not the pulse itself.
- **The agent CLI now covers four more μSR workflows needed by the WiMDA teaching
  corpus.** `reduce --period red|green|N` selects a named or numbered acquisition
  period and `survey` reports period counts and gross event totals;
  `integral-scan` builds and optionally fits integral-asymmetry ALC/QLCR field
  scans, including separate off-resonance
  baseline fitting; `fourier` stores an FFT and reports quantitative peaks; and
  `fit-global` performs a true coupled fit with named shared parameters and per-run
  field parameters. The packaged `asymmetry-analysis` skill documents when and how
  an agent should use each path, as well as the remaining MaxEnt and batch-global
  limits.
- **A `FermiStep` trend model fits a smooth step across a transition**, such as the
  weak-transverse-field asymmetry or the zero-field 1/3 tail through a magnetic ordering
  temperature: `y(T) = A2 + (A1 − A2)/(exp((T − Tc)/ΔT) + 1)`, with the low- and
  high-temperature plateaus `A1`/`A2`, the midpoint `Tc`, and the width `ΔT`. It is offered
  on a temperature axis under **Critical behaviour**, seeds its plateaus, midpoint, and width
  from the data, and matches the Fermi-function forms used in the μSR literature and Mantid's
  `SmoothTransition`. See `docs/reference/parameter_trending.rst` § "Transition step".
- **`HelicalPowder` and `HelicalCrystal` fit the exact zero-field lineshape of a helical or
  cycloidal magnet**, where the local field vector rotates on an ellipse between the cut-offs
  B_min and B_max. `OverhauserPowderCutoff`'s closed form is exact only for a field of fixed
  direction and, for a helix, misses the true lineshape by up to a third of the precessing
  amplitude as `ratio` falls; the new components evaluate the true distribution numerically to
  10⁻¹² — typically in under a millisecond per curve — with the same `frequency` (upper cut-off)
  and `ratio` parameters, so a fit can switch directly. `HelicalPowder` keeps the powder ⅓/⅔
  split and reduces to `OverhauserPowder` at `ratio` = 0. `HelicalCrystal` replaces that split
  with the orientation of the muon polarization, `theta_h` and `phi_h`, which also reshape the
  line because fields along the polarization do not precess. Both start with `phase` fixed at 0,
  since a zero-field helix has no true phase. See `docs/reference/fit_functions/oscillation.rst`.
- **The Batch tab is a series editor: it always has one series open, a browser click never
  resets it, and re-opening a recorded series restores its whole setup.** A **Series** section
  above **Model** names what is open (`<group or Standalone> · <model> · <range>`, or `Draft`
  before the first run) with a status tag (`Fitted n/n · HH:MM`, `Edited · results show last
  run`, or `Draft`), a selector menu of every series on the representation sectioned by owning
  data group, and `New series ▾` (from the browser selection, from a data group, or a copy of
  the open series), `Duplicate`, `Rename…` and `Delete…`. Selecting different runs while a
  series is open no longer rewrites it: a hint offers `New series from selection`, `Open a
  series for these runs ▾` or `Keep editing` instead. The fit range fields are the open
  series' own window, shown on the plot's range guides while the Batch tab is visible, separate
  from the Single tab's project-wide range. See `docs/reference/gui_usage.rst` § "Batch fitting".
- **A run can show every fit that covers it, not just the last one written.** One series per
  representation is *active* — driving the plot's default overlay, the Batch tab's open series
  and the Parameters chip rail together — and a `Fits` button on the plot toolbar (reading
  `Fits · N` when the run carries N fits) opens a menu over every fit that covers the displayed
  run: other series, plus the run's own single fit. Tick an entry to show or hide its curve
  (`Tick = show · ● = active series`); which series is active is chosen on the Batch tab or
  from a Parameters chip, never from the plot.
  See `docs/reference/gui_usage.rst` § "Batch fitting" and `docs/ARCHITECTURE.md` § "DataGroup
  and FitSeries".
- **The Parameters chip rail is sectioned by the data group each series belongs to**, with a
  swatch-and-name header per group and a header-less `Standalone` section for group-less
  series. A chip's context menu now reads `Open in Batch tab`, `Duplicate…`, `Rename…`,
  `Select members in browser`, `Show fit overlay` and `Delete series…`; double-clicking a chip
  opens it in the Batch tab. See `docs/reference/parameter_trending.rst` § "Panel layout".
- **Saving a project is crash-safe, and a dirty session autosaves itself.** `save_project`
  writes to a temporary file and swaps it into place atomically, keeping the file it replaced
  as one `.bak` generation. While a project has unsaved changes, a background timer (default
  5 minutes, `0` disables it) writes a `<name>.autosave.asymp` crash-recovery snapshot; opening
  a project whose autosave is newer than the file itself offers `Load autosave` or `Open saved
  file`. See `docs/reference/project_files.rst` § "Crash-safe save and autosave".
- **The agent CLI fits physical laws to a trend, and orders a scan by any quantity.**
  `asymmetry trend --model EXPR --param NAME` fits a parameter-vs-x law (`OrderParameter`,
  `Arrhenius`, `Redfield`, the `SC_*` gap models, `Linear`, sums of these) to one trend column
  with the desktop trend dialog's fit and seeding; `--xmin`/`--xmax`, `--fix`, `--initial` and
  `--exclude` control it, the output lists the runs left out and the flagged runs fitted, and the
  fit is stored under `trend_fits` in the series file. `fit-series` and `fit-global` take
  `--order sample_temperature_logged` (the logged sample temperature, now a `T log/K` column in
  `survey`) or any other name with per-run values from `--x RUN=VALUE,...`, such as a
  concentration or a foil count. `fit-global` now stores a trend table and prints its run-local
  parameters, so `trend` reads a simultaneous fit instead of failing with `KeyError: 'trend'`.
  Work directories written by an older release are refused with a message to reduce or fit
  again. See `docs/reference/agent_workflow.rst` § "trend".
- **`asymmetry recipe` writes a fit recipe for a model expression, and `wizard` takes
  `--include`/`--exclude`.** `recipe --expression EXPR --name NAME [--run N]` seeds a recipe
  the way every fit surface does, applies `--initial`/`--fix` and a `--tmin`/`--tmax` window,
  and prints every parameter name, so a model the wizard does not recommend — a weak-TF
  muonium line beside the diamagnetic one, a precession line in an LF run — is one command
  away. `wizard --include C,D --exclude C,D` adds components to or drops them from the scope
  preset, and the header line and `wizard/<run>.json` record them. The agent skill now has
  the agent decide what the system is before screening, with a table from system to scope
  and trend law. See `docs/reference/agent_workflow.rst` § "recipe".
- **`asymmetry survey` gives every alpha-calibration candidate its own measured alpha and
  flags an `ALPHA STEP`** where alpha moves by more than 10 % between consecutive candidates,
  so a folder whose calibration changed partway (a sample change, a moved detector) is not
  reduced with one run's alpha throughout. See `docs/reference/agent_workflow.rst` § "survey".
- **The agent CLI shows the spectral evidence it already has.** `fourier` detects peaks on
  the whole spectrum before restricting them to `--fmin`/`--fmax` (a zoom around a line no
  longer empties the table) and, when nothing is detected, lists the band's strongest maxima as
  candidates; `wizard` prints the lines its spectral search detected and the recommended
  model's fitted values; `survey` prints a `TEMPERATURE:` line naming runs whose logged sample
  temperature departs from the setpoint by more than 0.3 K and 1 %, in blocks of runs with their
  offsets. `wizard` and `fit-series` take `--tmin`/`--tmax`.
- **`survey` no longer reports relaxation leakage as precession.** A dominant spectral line that
  completes fewer than two cycles in the record, away from the Larmor frequency, is replaced by
  the fingerprint's damped-line scan result (or `none`); the `prec` column prints the frequency
  of an `other` line (`other@2.81`). Weak-TF muonium and a type-I superconductor's
  normal-domain line now show up where a false ~0.1 MHz line did. `trend --model` prints
  √χ²ᵣ-scaled errors first when χ²ᵣ > 1 and notes when the fitted parameter is one of several
  components of its kind; `wizard` prints a seeded `recipe` command for a detected line the
  recommendation does not fit, and no longer lists sub-cycle leakage as a line. The survey's
  `TEMPERATURE:` line gives the size of the departure.
- **`asymmetry audit` lists the numbers in a draft summary that no command printed.** Every
  command now appends its printed output to `cli-output.log` in its work directory, and `audit`
  holds a draft against those logs — catching the percentage changes, ratios and unit
  conversions an analyst writes in prose. `trend --model` prints `LAW NOT ESTABLISHED` when the
  fit failed, a parameter sits at a bound, or an error is as large as its value. See
  `docs/reference/agent_workflow.rst` § "audit".
- **`asymmetry survey` searches zero-field runs for spontaneous precession.** A ZF run's
  `prec` column reads `other@<MHz>` when the spectrum holds a line (static magnetic order —
  EuO's 29.9 MHz at 10 K, nickel's, a molecular antiferromagnet's) and `none` when it does not;
  it used to read `-` for every zero-field run. The `TEMPERATURE:` line no longer asserts which
  of the logged and setpoint temperatures is right.
- **`trend` names the law its series calls for, and `audit` is stricter on ratios.** Without
  `--model`, `trend` ends with the law the axis and parameters point to (Redfield for a rate
  against field, `OrderParameter` for a frequency against temperature, `Linear` against a
  supplied quantity) and warns when a rate is split between two components; `audit` lists
  whole-number percentages and "factor of" ratios no command printed.
- **A frequency series carries the survey's line beside the fit.** `fit-series` adds a
  `survey_line_mhz` trend column when its model fits a frequency, notes runs whose logged
  temperature departs when ordered by the setpoint, and `fit-global` notes that a shared rate
  over a many-field scan cannot show λ(B). A converged poor-χ²ᵣ trend law says it is the result,
  to be reported with its caveat.
- **`fit` and `fit-series` flag amplitudes the data cannot hold** (`amplitude_exceeds_data`:
  amplitudes summing past 1.5 times the record's early-time asymmetry); `audit` also lists
  "-fold" and "N times" multiples; a `Linear` trend against a supplied quantity says its slope
  is the rate constant to report.
- **`trend --model` judges a law on the scaled errors of its physical parameters.** An
  undetermined prefactor or offset no longer declares a law not established; the report gives
  the x span of the fitted points and each parameter's unit (Arrhenius `Ea` in meV), and notes
  a turning point that a monotonic law would be fitted across.
- **`fit`/`fit-series` flag `frequency_unresolved`**, a fitted frequency completing under two
  cycles in the record's informative window; the wizard's line hint adds the line to the
  recommended model with a small starting amplitude — written as recipe `line-<run>` — instead
  of replacing the model; `audit` ignores bulk arrays in the logged output and lists the
  vocabulary of a trend law no logged fit established.
- **`reduce --plot-tmax` zooms the PNG without cutting the stored reduction**, and `wizard`,
  `fit` and `fit-series` note runs whose stored reduction was cut by `reduce --tmin/--tmax`
  (a plot zoom had been silently starving later fits of the record). `fit-series` ends with the
  `trend` step; the two-rate hint names the single-rate recipe to refit with.
- **`fit-series` weighs the relaxation envelope's shape on every run.** For a recipe with one
  `Gaussian` or `Exponential` envelope, each converged run is refitted with the other one and
  the trend gains `envelope`/`envelope_dchi2` columns, with a note when the preferred shape
  changes along the scan (motional narrowing, on a temperature axis). A block of runs at one
  end of a precession scan with no survey line and a fit that does not describe them is named,
  with the relaxation-only commands for exactly those runs. `trend` no longer calls a
  frequency that holds within 10 % an order parameter, notes a law fitted against an axis it
  is not written in, and after a law not established names the next step (`--fix alpha=1`
  for `OrderParameter`, `--fix m=2` for `Redfield`, whose free `m` must be positive). The
  survey names a line-free run of a mostly transverse temperature scan that also belongs to a
  longitudinal field scan, and `audit` always lists numbers after difference phrases
  ("within about 2 G") and hedged ratios ("a factor of ~2").
- **Two instruments sharing one data folder can be told apart with `--instrument NAME`.**
  Every command with a work directory, and `alpha`, takes it, matched case-insensitively
  against the file prefix (`EMU` selects `EMU…` and `emu…`, one instrument across eras); a
  folder whose run numbers collide across instruments is refused, naming them, until it is
  given. The work directory is bound to *(folder, instrument)* — the manifest records it
  (work-directory schema 4; an older manifest reads as the whole folder, upgraded on the next
  `survey`/`reduce`) — and `survey` still lists every file regardless, measuring alpha and
  precession per file rather than per run number wherever a run number is shared.
- **`reduce --coadd` sums the named runs before reducing them as one, and `fourier
  --correlation` builds the muoniated-radical correlation spectrum.** `--coadd` combines the
  named runs at the count level (`combine_runs`, the GUI data browser's own co-add) and
  reduces the sum under the reduction options, storing it under the first run's number; every
  later command that reads it — `recipe`, `wizard`, `fit`, `fit-series`, `fit-global`,
  `fourier` — names its members
  on stderr (`Run N is co-added from runs …`). `fourier --correlation` reloads a reduced
  entry's source run(s) (a co-add's members, for a co-add) and pairs the radical lines of its
  forward/backward groups onto the hyperfine-coupling axis (`--correlation-field`,
  `--correlation-order` for the field and ratio-penalty order) — the CLI counterpart of the
  GUI's Correlation (radical) display mode, so co-adding several runs at one field for
  statistics and reading off a coupling no longer needs the GUI.
- **Fits across a series of stored results: `fit-global --groups` and `trend --from-fits`.**
  `fit-global --groups "a,b,c;d,e,f;…"` fits several simultaneous-fit groups in one
  invocation — a temperature series of LF triplets, say — storing each as its own `global`
  series `<name>-<i>` and the groups' shared parameters as a `global-batch` trend along
  `--group-order`/`--group-x`. `trend --from-fits S1,S2,… --param NAME [--fit PARAM[:EXPR]]`
  builds a `fit-trend` series from one stored trend fit's parameter per member series, so
  `--model Arrhenius` fits a rate constant's temperature dependence through several
  per-temperature `Linear` fits. Trend rows are now keyed by a string (a run number or a
  member series name) and `trend_fits` by `param:expression`, so two laws fitted to the same
  column no longer overwrite each other; a derived series is refused as stale once a member
  it read is refitted, replaced, or removed.
- **`integral-scan --background` subtracts the grouping's background before integrating,
  with its correlated error propagated into the point's error.** The same `tail_fit`/
  `range[:FIRST:LAST]` choices as `reduce`; a background that leaves no constant level (a
  failed estimate, or a reference-run background) now excludes the run from the scan with the
  reason, rather than integrating unsubtracted counts — a behaviour the GUI's Integral scan
  mode shares. `RFResonanceMuP`, given `nu_RF` as a start or fixed value, now seeds its muon
  and proton couplings by solving the resonance condition at the scan's own two dip fields
  instead of starting from the model's textbook defaults (the WiMDA school's benzene DEVA
  scan now fits from `--initial A_mu=470 --initial A_p=90`, which previously did not
  converge); every field-scan seed now sees the caller's `--initial`/`--fix` values before it
  runs rather than after.
- **A differential (red/green) ALC resonance fits as `LorentzianLCRPair`** (`f`, `B0`,
  `Bwid`, `dB`): the green period's Lorentzian less the same line `dB` below, for a red/green
  scan whose resonance is fitted to the *difference* of the two periods rather than either
  alone. It is seeded like the other LCR line shapes, and `integral-scan --period green-red`
  now reads each run's own red/green field-coil evidence — the NeXus loader records the
  red − green Hall-probe step as `period_hall_offset`, which the scan converts to gauss by its
  own slope of main field against Hall probe, never assumed — and prints the scan's mean offset with a
  ready-made `--fix dB=…`. With `dB` free the fit is degenerate at typical ALC field steps
  against typical line widths, which the reference docs now say.
- **`MuRepolarisation` seeds itself from the data's half-rise(s).** `a_Mu` and `A_hf` are
  read from each rise's half-field (the exact identity `B0 = A_hf/(γₑ+γ_μ)`), `a_Dia` from
  the low-field plateau; several terms are seeded together like the LCR components, each
  transition located in turn from the residual after the last, so a muoniated radical whose
  repolarisation curve keeps rising past one isotropic term's saturation now fits as a sum of
  terms from seeds alone (two terms on the WiMDA school's benzene repolarisation scan reach
  χ²ᵣ ≈ 26 with A_hf ≈ 943/5429 MHz, with no `--initial`). A general N-nucleus radical model
  remains future work.
- **`survey` of a folder that only contains the experiment says so.** A folder with no run
  files of its own but immediate sub-folders that hold them is refused, naming those
  sub-folders with their run counts, instead of reporting an empty survey.

### Changed

- **Project schema bumped to v22: a top-level `joint_fits` list records each
  joint fit's members, shared-parameter table, and last result.** Purely
  additive — a pre-v22 project migrates with an empty list and every series
  unstamped. Each `batches` entry gains two optional fields once a joint run
  has recorded onto it: `joint_fit_id` (the owning record, or `null`) and
  `shared_params` (`{this series' own parameter name: shared name}`), both
  display state ignored by the series' own recipe identity. See
  `docs/reference/project_files.rst` § "Joint fits (schema v22)".
- **Manual t0 is now a signed offset from each run's own file t0, not a stored
  absolute bin.** One profile therefore shifts every run in scope by the same
  amount however their individual headers differ, and the spinbox shows the
  resolved absolute bin for whichever run is selected. Project schema bumped
  to v21: a pre-v21 absolute value is carried over unconverted and turned into
  the equivalent offset on project open, once the run it was typed against is
  known; a Manual policy that turns out to resolve to a zero shift on every
  run in its scope — a mislabelling left by the old value-comparison
  inference — is healed to From file, with one log line per repaired profile.
  See `docs/reference/project_files.rst` § "t0 policy (schema v21)".
- **ISIS header bins (`t0_bin`, `first_good_bin`, `last_good_bin`) now decode
  as 1-based deterministically, and the exact `time_zero` — not just the
  nearest integer bin — sets the time axis.** A 1,245-file survey across
  EMU, HiFi, MuSR and ARGUS confirmed the 1-based, inclusive convention
  (`last_good_bin == n_bins` in every file; `t0_bin == floor(time_zero /
  resolution) + 1` in every unambiguous one) and replaces an axis-vote
  heuristic that could get an exact-edge file wrong. Every time stamp is now
  the bin centre minus the file's exact `time_zero` rather than the coarser
  `(bin − t0_bin) × width`; on ISIS and MusrRoot files whose t0 sits off the
  bin centre, **some existing TF fits move by up to half a bin (up to 39° of
  phase at 16 ns binning and 0.1 T) — correctly.** See
  `docs/reference/loading_data.rst` and `docs/reference/detector_grouping.rst`
  § "Time-zero (t0) modes".
- **Auto-detect now gives every detector its own time-zero**, the model
  musrfit's `musrt0 -g` writes, instead of shifting the whole run by one
  common amount. The t0 row reports the detection as the file bin plus the
  **median per-detector shift** with the *range of those shifts* as its spread,
  and a detector counts as an outlier when it disagrees with the *other
  detectors* about the shift rather than with its own header (*Detectors 1, 2,
  … disagree with the other detectors' t0 shift by more than N bins*). On data where
  detectors legitimately sit at different times — PSI headers carry a t0 per
  detector — the old median-of-estimates versus maximum-of-headers comparison
  measured two different quantities: on a 15-detector GPS run with two
  detectors 170 bins early it shifted every detector 10 bins, dragged the good
  window into the prompt peak (asymmetry at the first good bin read 40–70 %
  instead of ~20 %) and reported a 180-bin detector spread that was only the
  detectors' real stagger. See `docs/reference/detector_grouping.rst`
  § "Time-zero (t0) modes".
- **The t0 tolerance now follows the data's binning instead of a fixed bin
  count.** Every t0 check is judged against the larger of its source-family
  floor (2 bins continuous, 3 pulsed) and the measured width of the feature t0
  was read off — the prompt peak's FWHM, or the pulse's 10 %→90 % rise. A bin
  index cannot name a peak's centre more precisely than the peak is wide, and
  the same PSI peak spans one bin at 1 ns binning and 4–11 at 98 ps: against the
  bare floor, a few tenths of a nanosecond of jitter on a 98 ps GPS run reported
  six of its fifteen detectors as disagreeing about time zero.
- **The verdict messages moved off the t0 line into a `⚠` button beside it.**
  The line is now `File: bin F · Detected: bin D (strategy, spread S) · Δ d`
  and nothing else, so it keeps one shape whatever a run says; the button
  appears only when there is something to report, tinted by severity, with
  every message in its tooltip and in a click-to-read popup. The grouping
  window opens wider to fit the single-line label, and its default size is now
  derived from the UI font and capped to the screen's work area.
- **Re-running a series with an identical setup replaces its results in place; anything else
  records a new series.** The check compares the Batch tab's recipe (model, parameter rows,
  fit range, seeding, co-add) and effective member set against the series open in the Batch
  tab first, then the representation's active series, then the newest series already
  describing the same analysis — so a truly identical re-run replaces its series wherever it
  lives, which also keeps the Global Fit Wizard's per-phase re-applies from stacking a series
  per phase-apply. A different window, model, classification or member set now always records
  a **new** series instead of silently overwriting the old one, even when it shares the same
  owning group and model the old signature-based matching used to key on.
- **A single fit no longer joins, alters or diverges a series.** Batch, global, grouped and
  scan recording paths stopped writing their members' own fit slots; a run's slot holds only
  its own Single-tab fit, so a run can belong to any number of series without one silently
  overwriting the others' per-run state. Because a member never stores its series' fit, the
  divergence concept — a member's stored model disagreeing with its series' canonical one —
  cannot occur and is gone, along with its `⚠` glyph (the glyph now means only that the
  series' membership changed since it was last run). Trend gating is now per series
  (`FitSeries.trend_excluded_runs`) rather than a flag shared by every series that happened to
  contain the run.
- **Series chips and default labels read `<model> · <fit-range>[ · <group>]`** instead of the
  four previously inconsistent conventions, with ` (2)` appended when a group already holds a
  series with the same model and range; a user-given rename is untouched.
- **Project schema bumped to v20.** Every recorded series gains its `recipe` (seeded, on
  migration, from its canonical model, parameter roles and first member's template) and
  `trend_excluded_runs` (from members previously marked `include_in_trend=False`); a
  representation slot recorded as a batch/global member is dropped entirely (its result
  already lives on the series), and every remaining slot loses `batch_id`, `diverged` and
  `include_in_trend`; a top-level `active_series` map records each representation's newest
  model-bearing series as active. See `docs/reference/project_files.rst` § "Fit series recipe
  and active series".

- **The packaged `asymmetry-analysis` skill picks the Kubo–Toyabe family by physics, and
  no longer reads an empty FFT peak table as an absent line.** Two Sonnet evaluations of the
  new workflows failed on these: a dense nuclear-moment electrolyte was fitted with a
  Lorentzian Kubo–Toyabe because AICc preferred it, and a cold Fourier spectrum whose peak
  table was empty was reported as featureless even though the same session's survey and
  time-domain fit both showed the line. The skill now separates the Gaussian KT of a dense
  moment array from the Lorentzian KT of dilute moments (motion being the rate `nu` on top of
  a Gaussian `Delta`), and requires a missing FFT line to be reconciled against the survey's
  precession column and the run's own fit before it is described as absent.

### Removed

- **The grouping window's "Compare vs raw (uncorrected)" checkbox and pager stop**
  — the compound ghost (no deadtime, no background, α = β = 1) could sit ~10⁷ %
  off-scale on an uncorrected FLAME run and could not be attributed to any one
  setting; the compare pager now cycles deadtime → background → α → β. See
  `docs/reference/detector_grouping.rst` § "Comparing a correction's effect".
- **Divergence marking** (`FitSeries.diverged_runs`, `mark_diverged`/`clear_diverged`/
  `is_diverged`, `ProjectModel.refresh_divergence`, the trend pill's `⚠` divergence glyph and
  the Data Browser's amber "diverged" tint for a fit series) — impossible now that a batch or
  global fit never writes a member's own fit slot.
- **Signature-based series superseding and load-time dedup**
  (`ProjectModel._series_signature`, `remove_superseded_batches`, `dedupe_batches`) — replaced
  by the open-series-first identity check above; two series that differ only in fit range are
  now kept side by side rather than one silently replacing the other.
- **The "Run batch fit" button label** — the Batch tab's run button now reads `Run series`,
  reflecting that it edits and records one series rather than firing an anonymous batch.

### Fixed

- **HiFi red/green runs are deadtime-corrected with their own good frames.** The
  loader took a two-period run's good frames from the first two of the DAE's four
  (ramp up, field on, ramp down, field off), so red read 0 frames, fell back to
  1, and `--deadtime from_file` pushed its asymmetry from 0.41 to 0.55. It now
  reads `frames_period_daq`, one count per data period.
- **HiFi runs swept with the Z coil on a persistent main field report the field
  the muon sees.** Such a run records only the Z offset (`F=50` with the main at
  20900 G); the loader now adds the logged main field, keeping both parts in the
  metadata, so the benzene solution scans sit at ~20.9 kG, not at ±350 G.

- **The fit wizard no longer reads a geometry token as fluorine.** A run titled `EuO TF60G`,
  `EuO ZF` or `sample LF100` "suggested fluorine" and promoted the F–μ–F family; an `F`
  directly after `T`, `L` or `Z` is now never taken for the element (no element symbol is one
  of those letters, so `CaF2 TF20` still is).

- **An edited `t_good Offset` or `Last Good Bin` no longer reverts to the
  file's own value the next time the grouping resolves.** Both were
  recomputed from each run's per-detector good-bin tables on every
  resolution pass — a profile reassignment, reopening the grouping window,
  or a project reopen — so an edit survived only on a run whose loader
  emitted no such tables, and every real PSI, MusrRoot and NeXus file has
  them. The good window is now a stored profile policy
  (`good_window_policy`), written only when `Manual` is selected, so an
  existing project round-trips unchanged and no schema bump is needed. See
  `docs/reference/project_files.rst` § "Good-window policy".
- **A freshly loaded PSI/ROOT run no longer opens the grouping window already
  in Manual mode.** The mode was inferred by comparing the run's stored common
  t0 against the *maximum header t0 over every detector*, rather than just the
  forward/backward analysis groups, so any out-of-group detector with a later
  header t0 flipped the mode. `T0Policy.mode` is now an explicit, stored
  field — never inferred from a value comparison for a payload written from
  now on.
- **A Manual or Auto-detect t0 policy now shifts grouped Fourier, MaxEnt and
  count-domain fits, not just reduction.** Every per-detector alignment in the
  app reads through one resolver (`effective_detector_t0_bins`); previously
  only reduction and forward/backward grouping honoured a policy shift, so
  the other analyses silently kept aligning on the file t0 regardless of the
  chosen mode. MaxEnt's time axis, which was built from the *shifted* common
  t0 while its counts stayed aligned on the file value, is also corrected.
- **A file with no time-zero in its header no longer silently reduces on bin
  0.** A missing or zero header t0 is now recorded as such (`t0_source =
  "missing"`) and resolution runs the automatic search and uses its
  consensus, with a warning shown in the grouping window and the run info
  window until the run has one.
- **Promote t₀ moved the stored time-zero in the wrong direction.** The
  count-domain model evaluates `t_eval = time + t0`, so a *positive* fitted
  t0 means the data's stamps run early against the physics — the stored zero
  was too late — but the promotion added the fitted offset instead of
  subtracting it. A run whose stored t0 was corrupted by +3 bins, for
  example, fitted an offset of +1.9 bins and was promoted from bin 103 to
  105 (the true value was 100); it now moves towards the true value. See
  `docs/reference/count_domain_fitting.rst` § "Promoting α, t₀ and the
  background".
- **A grouping profile whose analysis groups differ from the loader's default
  pair no longer resolves to a payload that contradicts its own alignment.**
  The common time-zero is a maximum over the analysed detectors and the good
  window is the intersection of their own windows relative to it, so copying
  the loader's `t0_bin` and window verbatim left the payload naming a
  different bin from the one reduction aligned to (bin 1606 against an
  alignment of 1612 on a 15-detector PSI GPS run). `t0_bin`, `first_good_bin`,
  `last_good_bin` and `t_good_offset` are now re-derived for the profile's own
  pair; files carrying one common t0 and window for the whole run keep the
  loader's values exactly.
- **A Fixed or Global value typed on the Batch Fit tab is the value the fit uses.** After a
  batch (or the single fits it inherits from), the next fit replaced the table's Fixed and
  Global values with the average of the earlier results, so a parameter re-fixed at a new
  value was silently held at its previous one while the table showed the new number. The
  table is now the only source of those values: the inherited average is written there once
  when new results arrive, and re-selecting the same runs no longer writes it back over an
  edit. The grouped (multi-group) batch had the same fault and is fixed the same way.
- **A fitted curve is drawn over the fit range you actually set, including a minimum of 0.**
  The overlay was sampled from the cropped fit dataset's own surviving bins rather than the
  literal range typed into the Fit range fields, so a range set to start at 0 could still draw
  the curve starting from the first bin above 0 (e.g. 0.01 µs) whenever no bin landed exactly
  on the boundary — looking like the fit was never asked to start at t=0. The crop now carries
  its requested boundary with it, and single and batch fit curves are drawn from that literal
  range.
- **A joint fit draws each member's curve over that series' fit range, like a Batch run.**
  The curves were evaluated only at the member's own data points, so they stopped at the first
  bin instead of reaching back to a range starting at 0, joined the bins with straight lines
  (visibly faceted on an oscillation), and carried no component curves. They are now sampled
  on the same dense grid over the series' recipe window, with components, as a Batch-tab run
  of that series.
- **`integral-scan --period red|green` and `alpha --period red|green` report the run number
  the file was reduced from, not the internal `run*1000 + period` encoding a period dataset
  carries — a period-selected `green-red` scan and its run-ordered x axis do the same.**
  Every exclusion, point and error message named the encoded number instead, which never
  matched a run number in the folder.
- **`recipe --run` seeds a fit's amplitudes positive and its frequency from the applied
  field.** An amplitude-role parameter was seeded with whatever sign the record's early-time
  value carried, rather than positive with the sign folded into `phase` (0 or π, the fit
  wizard's own rule); a `frequency` parameter is now also seeded from the field's Larmor
  value when it sits below the run's Nyquist frequency, marked run-bound so `fit-series` and
  `fit-global` re-seed it per run rather than carrying the first run's frequency down a scan
  of changing field.
- **HiFi's own longitudinal decoupling runs, which the file stamps `TF`, are now reported as
  longitudinal.** `survey` gains a `coils` geometry source, between a measured precession line
  and the file's own stamp, that reads the run's own logged `Field_Main`/`Field_Z` (axial)
  against `Field_X`/`Field_Y` (transverse) instead of trusting the file's field-state token,
  which HiFi sets to `TF` even on runs with no transverse field at all; it is marked `+` in
  the survey's `geom` column.
- **A PSI run with no `.mon` temperature sidecar can still report a logged sample
  temperature.** The PSI-BIN header carries four unlabelled sensor readings that were
  recorded nowhere; sensor 1, which tracks the sample (not the setpoint, which sensor 0
  tracks) on every GPS/GPD run checked, is now taken as `sample_temperature_logged` when it
  is steady and within a factor of two of the setpoint — never beside a `.mon` sidecar, which
  is the run's own labelled log and always wins.
- **A NeXus run's logged sample temperature is no longer dragged off by a handful of
  sensor-dropout samples mixed in with genuine readings.** ISIS logs a disconnected sensor's
  dropout as exactly 0 K; the mean was taken over the whole run-active record and only
  discarded wholesale if *every* sample was 0 K, so a few dropout samples among many real ones
  understated the mean instead of triggering the guard. Dropout samples are now dropped
  individually before the mean is taken, shifting several corpus folders' logged temperatures
  by 0.1–2.3 K. (This does not reach every implausible reading: a controller-channel echo or a
  railed sensor that reads one steady, physically plausible value for the whole run looks the
  same as a genuine log and needs a rule this fix does not add.)

## [0.20.0] - 2026-09-15

### Added

- **An `asymmetry` command-line workflow drives a whole μSR analysis without the GUI, for
  scripting and for AI coding agents.** `survey`, `alpha`, `reduce`, `wizard`, `fit`,
  `fit-series` and `trend` wrap the same core engine the desktop application uses, in the order
  an analysis runs, each with a `--json` machine-readable payload and, on the six analysis
  commands, `--plot` for headless PNGs (framed on the informative window and, for a trend, on
  its clean points). `survey`, `reduce`, `wizard` and `fit-series` persist their state in an
  `./asymmetry-work` work directory — a survey, cached reduced spectra keyed on a digest,
  wizard screenings, fit recipes, and series results — so state persists between separate
  invocations without a long-lived process; `fit` and `trend` read it and add only what
  `--plot`/`--csv` asks for, and `alpha` and `info` are stateless. The work directory is
  visible and lives in the directory the command is run from, not in the data folder (which is
  routinely a read-only share or archive), and it holds one data folder's session: a command
  pointed at a second folder says so rather than mixing two folders' runs in one cache, and
  `--workdir asymmetry-work-<name>` gives that folder a session of its own.
  `wizard` writes a fit recipe (model, parameters, time window) from its recommendation, the
  sole contract between screening and fitting; `fit-series --start RUN` chains a series outward
  from the run you screened. Install the new `agent` extra
  (`pip install "asymmetry[agent]"`, matplotlib + h5py) for the plots and NeXus loading. See
  `docs/reference/agent_workflow.rst`.
- **A packaged `asymmetry-analysis` skill teaches an AI coding agent to drive that workflow
  end to end**, with `asymmetry skill install --agent claude|codex` (`--project` for a
  per-directory install), `asymmetry skill check`, and `asymmetry skill uninstall`. The skill
  carries the decision rules an analyst applies at each step — which model family the physics
  calls for, what a fitted amplitude means, when to fix a parameter from a reference run — and
  a summary template whose numbers must all come from command output. `tools/agent_eval/`
  adds the rubric-driven harness used to evaluate an agent against it. For developing the
  skill, `asymmetry skill install --link` symlinks the packaged skill instead of copying it,
  so edits in a checkout reach the agent without reinstalling.
- **`asymmetry survey` measures transverse-field precession instead of trusting the file's
  field stamp.** Every run with a recorded non-zero field is reduced and fingerprinted, and its
  dominant line compared with the Larmor frequency of that field (γ_μ/2π × B): a new `prec`
  column reports `larmor`, `other` (an internal field, as in an ordered magnet), `none` or `-`
  (zero field, or a Larmor frequency above the record's Nyquist). Measured Larmor precession
  now yields both calibration candidates and the run's geometry — shown as `TF*` — so a folder
  whose files record no field state at all, like ISIS EMU's from 2024, no longer reports "no
  calibration candidates", and a longitudinal decoupling run stamped `TF` is no longer offered
  as one, nor reported as transverse: a stamp the spectrum refutes reads as no geometry rather
  than a claim the data contradicts. Scans are now grouped by instrument and the held quantity
  rather than by geometry, so two instruments in one folder never merge and a scan that
  resolves only in part stays one scan with a note saying how its members broke down.
  `asymmetry alpha` applies the same rule and says in words whether the run precesses at
  the Larmor frequency; `asymmetry wizard` takes the survey's resolved geometry as its default.

### Fixed

- **The fit wizard's "sample name suggests fluorine" sniff no longer fires on ISIS's
  `F=<gauss>` title convention.** The token match looked for a bare `F` anywhere in the run's
  title or sample text, so an ISIS title like `nickel_T=100_F=0` — the field, not a sample name
  — read as a fluorine hint and promoted the F-μ-F candidate family on every ISIS run, in the
  GUI wizard as well as the CLI's. The token now excludes an `F` immediately followed by `=`.

## [0.19.0] - 2026-09-14

### Added

- **Resting the pointer on a row of the Fitted parameters window now rings that
  run's point on every trend plot.** Matching a table row to a point was
  otherwise a matter of counting along the abscissa. The ring follows the
  pointer on each expanded card in Subplots mode and on both axes of a twin-axis
  Overlay, tracks whichever lens the axis carries, and marks excluded and
  flagged members like any other point — it says *where this run is*, not
  whether it counts. It is drawn straight over the existing plot, so sweeping
  the table never triggers a redraw.

- **Several `.asymp` projects can now be open at once in the same window,
  switched with tabs, instead of one project per window.** A tab strip sits
  on the menu-bar row, to the right of the menus, so it costs no extra height
  on Windows/Linux. Each tab is a fully independent project — its own data
  browser, plot, fit panel, Fit Parameters panel, grouping profiles, saved
  views, and unsaved-changes state — with nothing shared between projects, so
  comparison is by eye or by exporting tables. **File → New Project** always
  opens a new tab; **File → Open Project…** and **File → Recent Projects**
  reuse the current tab only when it is untouched and empty, otherwise they
  open a new tab, so opening a project never raises the unsaved-changes
  prompt. **File → Close Project** (`Ctrl+W`) and a tab's `×` close that
  project's tab, prompting to save first if needed; closing the last tab
  leaves one empty `Untitled` tab rather than quitting. **File → Exit**
  (`Ctrl+Q`) walks every tab's unsaved-changes prompt in turn, and the first
  **Cancel** aborts the whole quit. A fit started in one tab keeps running,
  and reports back into that tab, when you switch away. See
  `docs/reference/gui_usage.rst` § "Working with several projects".

- **Three fit components describe a powder sample's Overhauser field distribution, covering both a
  single-cut-off (incommensurate) and a general two-cut-off (helical or collinear) magnetic
  structure.** `OverhauserPowder` splits the polarisation of an incommensurate, single-site powder
  into the exact powder fractions — a non-precessing ⅓ tail relaxing at `lambda_L` and a precessing
  ⅔ fraction following the `Bessel` line shape at the distribution edge `frequency`, relaxing at
  `lambda_T`. `OverhauserPowderCutoff` and `OverhauserPowderCentre` fit the same two-cut-off
  lineshape in two interchangeable parametrisations of the same body — the cut-off form
  (`frequency` = upper edge, `ratio` = B_min/B_max) is convenient for sharing the structural
  `ratio` across a series and trending `frequency` as the order parameter, while the centre form
  (`frequency` = centre, `delta_frequency` = half-width) fits the two edges independently or
  matches literature written that way; the Fit Parameters panel's **Create Composite Parameter**
  converts between them with propagated uncertainties. The Fit Wizard offers `OverhauserPowder`
  and `OverhauserPowderCutoff`, each with an optional extra `Exponential`, in its **Precession** family
  for both the single-run and Global Fit Wizards. See
  `docs/reference/fit_functions/oscillation.rst` for the full lineshapes, the narrow-distribution
  approximation the two-cut-off form makes (and when to fall back to `OverhauserPowder` instead),
  and the literature references.

### Changed

- **The Fit Parameters panel is now a stack of per-parameter cards instead of
  a Y-parameter table above one shared plot.** Checking a chip on the new y
  rail opens (or closes) that parameter's **card**, which carries its own
  `Fit`, `log`, and `ƒ` (axis-transform) controls next to the figure they
  act on; collapsing a card replaces the figure with a small sparkline, and
  dragging its grip reorders the stack. The `Fit` button now reads `Fit…` /
  `Fit ✓` / `Fit ⚠` / `Global fit ×N…` in place of the old `Model Fit` /
  `Model Fit*` labels. A fitted card also carries a `χ²ᵣ 0.89` chip coloured
  by the fit-quality verdict, whose tooltip names the verdict band and every
  fitted parameter, and which opens a non-modal per-parameter
  `Fit results — λ (µs⁻¹)` window: the model and verdict chips over a
  `Parameter` / `Value` / `Unit` table in the parenthesised-uncertainty
  convention (`35.8(5)`), the fit's provenance, range and error mode, and
  `Copy` / `Edit model fit…` / `Close`. A
  `Subplots` │ `Overlay` toggle replaces the old `Plot mode` combo (`Overlay`
  is `Single Axes` renamed), and the fitted-parameter table moves into a
  non-modal `Fitted parameters` pop-out (the rail's `Table` button, with
  `Copy TSV` and `Export…` beneath it) in place of the old `Show table`
  dialog. Exports, `Show components`, and the Knight-shift shortcut move into
  the rail's `⋯` and `+` menus; a derived parameter's `New/Edit composite`
  and `Remove` buttons become `Edit derived…` / `Remove` on its card's
  right-click menu. The removed `Axis transforms` and `Derived parameters`
  sections fold into the ƒ buttons, and the `Add Label` / `Clear Labels` bar
  becomes a right-click menu on every plot — a card's figure or the Overlay
  canvas — offering `Add label here…`, `Edit label…` / `Remove label` over an
  existing label, and `Clear labels`; a trend point's
  `Exclude from trend` / `Include in trend` action joins the same menu.
  Focusing a card (**⤢**) is now purely a size gesture. The series pills are
  now short handles — a series' run range (`394–397`), or the name you gave
  it, with the full name on the tooltip and the model appended when two series
  share a run range — and the strip wraps instead of widening the panel, so a
  second series no longer pushes the dock off a 13-inch screen; the footer
  gained a first row naming the series on screen in full (`2 series`, names on
  its tooltip, while an overlay is selected). See
  `docs/reference/parameter_trending.rst`.

- **The Parameters dock and the `Fitted parameters` pop-out now open at the
  size their contents need.** The cards in the dock divide its height between
  them instead of overflowing it into a scrollbar, the right-hand deck opens
  at least as wide as the Parameters panel's rails require (so it no longer
  opens with a horizontal scrollbar on a 13-inch screen), and the pop-out
  table opens at its full column width — capped to the screen, and never
  shrinking a window you have already resized.

- **A parameter's y-axis transform (Redfield, Arrhenius, a custom expression)
  is now set per parameter instead of once for every selected Y parameter.**
  x is one shared coordinate across every card, but y is a different physical
  quantity per card, so one lens across dimensionally unlike parameters (σ²
  beside a raw β, ln ν beside a linear λ) was only coherent while the panel
  was used one parameter at a time; each card's `ƒ` button now sets and shows
  only that parameter's own lens. A project saved before this change migrates
  on load: a `plot_mode` of `Single Axes` reads as `Overlay`, and a legacy
  single `y_transform` applies only to the parameters that project had
  selected at save time (a parameter that was not selected never showed the
  old lens). With three or more parameters overlaid on one axis, each
  legend entry now names that parameter's lens (`1/λ (µs)`, `ln σ`) in the
  plot and the GLE export, and the shared axis reads `Parameter value`.

- **The Single and Batch fit tabs now share one control grammar: a model
  row, a Parameters rail, and a Results card.** Beneath the formula,
  `Edit Function...` / `Fit Wizard...` / `Global Wizard...` become one
  wrapping row of `Edit…` and `Wizard…` buttons. Three chips above the
  parameter table — `Bounds`, `Links`, `Batch` (only `Bounds` on the Batch
  tab, off by default there) — show or hide the Min/Max, Link/Tie and
  Batch-role columns as a group; hiding a column never loses what it says,
  since a linked or tied row still paints a small `⇄2` / `ƒ` badge in its
  Value cell, and a `↗` button pops the full eight-column table out into its
  own window with `Copy TSV` and `Close`. Every column drags like a
  spreadsheet's: widening one pushes the columns to its right along, and
  whatever width they leave over goes to the value column, so a parameter
  table never ends in a band of empty grid. A `χ²ᵣ 0.979` verdict chip appears
  beside `Fit` once a run completes and opens that fit's own results window.
  The Batch tab's single `"min, max"` bounds column splits into separate
  `Min` and `Max` columns, matching the Single tab, and its `?`
  parameter-classification help box becomes an `ⓘ` button beside the
  **Parameter Classification** title, whose popover names each role and what
  it does. `Run Batch Fit` is now `Run batch fit`
  (`Run grouped fit` for a grouped fit), and its run row carries a verdict
  chip once a run completes, reading the count of runs that converged
  cleanly beside the count that failed or converged with a warning
  (`3 ✓ 1 ⚠`), with the full sentence on its tooltip. The prose
  `#resultBox`, the `?` help button, `Pull diagnostic…`, and the
  carry-forward badge all fold into one `FitResultsCard`: a tag (`Fit ✓` /
  `Fit ⚠` / `Batch ✓` / `Batch ⚠` / `No fit yet`), a `seeds from <run>` /
  `carried seeds` tag while a form is carried rather than fitted for the
  displayed run, and the hand-offs as footer buttons — `Diagnostic…`,
  `Add to series…`, `Send to Batch →` on the Single tab; `Use as seeds`,
  `Trends →` on the Batch tab (`Send to Batch →` on the Multi-Group panel's
  single-fit tab). A batch's card shows one verdict chip per run
  (`3001 ✓ 0.98`) that opens that run's own results window, and `Trends →`
  brings the Parameters panel to the front with the batch's own series
  already selected. See `docs/reference/gui_usage.rst` § "Fitting panel".

### Removed

- **The Single tab's `More…` overflow menu.** `Drop background` is retired —
  remove the term in the function editor instead (delete the `Constant`
  component), since that is what the action did under the hood; `Send to
  Batch` and `Add to Series...` move to the Results card as `Send to Batch
  →` and `Add to series…`.
- **The Batch tab's `?` parameter-classification help box** (a `QMessageBox`).
  Replaced by an `ⓘ` button beside the section title whose popover lists the
  four roles — no dialog to dismiss, and no permanent hint line spending two
  rows of a narrow dock on text that is read once.
- **The `#seedingSignpost` frame and the single-fit carry-forward badge.**
  Their content folds into the Results card: the signpost's advisory
  sentence is now part of the card body and arms `Use as seeds`; the
  carry-forward badge becomes the card's `seeds from <run>` meta tag.

### Fixed

- **"Recursive repaint detected" on startup and after every trend redraw.**
  The Parameters panel's hover ring re-blitted each canvas from inside the
  draw that had just completed; the Qt canvas runs a pending draw from its
  own paint event, and a blit is a synchronous repaint, so Qt logged the
  recursion (and a painter with no engine) three times per redraw. The
  post-draw ring is now put back by the hover timer instead.

- **Locating moved data files now works for a project saved on Windows and opened on
  macOS or Linux.** The "Locate Data Directory" fallback took each stored path's file
  name with the host's path rules, so a `C:\...\run.root` path had no separator on POSIX
  and the whole path was joined onto the chosen folder; the files were never found and
  every run was skipped. File names are now split with Windows-aware rules on every
  platform, and the "Data Files Not Found" prompt lists bare file names instead of
  full paths.

- **macOS: clicks inside a project tab landed at the wrong position.** The native
  menu bar gave each project page its own window before the shell hosted it, so
  every press in the tab was mapped through that stale window and offset by the
  shell's client origin; a hosted page is now built as a plain child widget from
  the start.

## [0.18.0] - 2026-09-06

### Added

- **The Global Fit Wizard can now split a series at a transition into
  independently-fitted phases, instead of forcing one model across a break it
  cannot describe.** A screening pass looks for the smallest total penalty
  (BIC per segment plus a per-break cost, in the style of Killick, Fearnhead &
  Eckley, J. Am. Stat. Assoc. **107**, 1590 (2012), scored with the modified-BIC
  penalty floor of Zhang & Siegmund, Biometrics **63**, 22 (2007)) over every
  way of partitioning the series into contiguous phases of at least three runs,
  and shows the whole penalty path — not just its own pick — in a new
  **Transitions** card on the Result page, with the largest admissible break
  count pre-selected. Selecting a row and pressing **Optimize phases** runs the
  coupled search on each phase independently (plus the neighbouring solutions
  the wizard checks to confirm its pick); **Apply phases** then nests one data
  group per phase under the series group and records one global-fit series per
  phase. Phase data groups render in the Data Browser as coloured sub-headers
  beneath their series, with a 4 px stripe on every member row, a "Move to
  phase ▸" override on any run, and an ⓘ popover naming the phase's model, fit
  state, shared parameters, and boundary estimates; a run the partition leaves
  out renders as an excluded, hatched member of the series instead. The Fit
  Parameters trending panel colours a phase-owned series by its phase, and for
  the active series shades its run range and draws its boundary estimates
  (with an uncertainty band) directly on the plot — mirrored in the GLE
  export. Project files gain six additive `data_groups` fields for this
  (`parent_group_id`, `phase_ordinal`, `phase_range`, `phase_boundaries`,
  `phase_color`, `phase_provenance` — schema v19). An oscillation that dies out
  along the series counts as a transition in its own right: a damped-cosine
  template is treated as oscillatory on a run only while at least one of its
  line amplitudes exceeds twice its own fitted uncertainty. Where every line has
  collapsed into the envelope the template is describing relaxation rather than
  oscillation, so it is no longer offered as an oscillatory phase there and the
  break is placed where the lines stopped instead of being carried across them
  by a template that merely still scores well.

- **The fit wizard now measures a heavily damped line's envelope instead of
  guessing at it.** The early-window crop ladder added in 0.17.0 could see such
  a line but could not describe one: it inferred an envelope from whichever
  crop happened to find the peak, its lines could not form a multiplet on their
  own, and no candidate model in the portfolio combined a damped oscillator
  with the slow relaxation such a line always decays into — so a spectrum with
  two strongly damped lines still ended up recommended as `Exponential +
  Constant` with High confidence. The wizard's damped-line pass is now a
  **matched-apodisation scan** (`asymmetry.core.fitting.damped_line_scan`): the
  record is apodised with `exp(-t/τ)` over a geometric ladder of lifetimes and
  transformed unwindowed, so a line whose own envelope is `exp(-λt)` peaks on
  the rung where `τ = 1/λ` — a filter matched to the signal — and the rung that
  finds it measures its damping rather than inheriting a crop length. No crop
  is asked of the caller. Each candidate is then verified by an exact weighted
  linear Δχ² against a slow-decay dictionary and accepted on a
  look-elsewhere-corrected threshold `2·ln(N_trials / 0.01)`; an accepted line
  is subtracted from the record and joins the nuisance basis before the ladder
  is rescanned, so a strong line's skirt cannot manufacture a second one. Lines
  reach the wizard as `DetectedPeak(source="damped_scan")` carrying the
  measured rate, amplitude, phase, and Δχ², and the full `DampedLineAnalysis`
  is attached to `PeakAnalysis.damped_lines`. Over 400 synthetic non-oscillatory
  records — noise, exponential, stretched-exponential, and Kubo-Toyabe — the
  scan accepts nothing.
- **Relaxing multi-line candidates.** A single accepted scan line is enough to
  build `Σ(Osc×Env) + Exp + Const` candidates — one damped oscillator per line,
  up to three, with exponential or Gaussian envelopes — seeded throughout from
  the measurement (frequency, rate, amplitude, and phase), with rate bounds
  that always contain `λ/4` to `4λ`. Without the slow relaxing term the fit
  spends an oscillator describing the background instead; with it, a heavily
  damped spectrum gets a damped-multiplet recommendation blind. An accepted
  line also promotes the oscillatory family for detailed fitting, the way a
  recognised multiplet pattern does.
- **Large records are fitted on a rebinned copy.** Above roughly 8 000 points
  the candidate fits run on a value-rebinned copy of the record, with the
  factor capped so the highest seeded frequency keeps at least eight samples
  per cycle. Line detection still runs on the full record, where the bandwidth
  is. The recommendation records what it used as `rebin_factor` and
  `analysed_points`, the wizard says so above the result, and the docs state
  that every information criterion refers to that record.
- **The wizard analyses the whole record, not the plot's fit range.** A heavily
  damped line lives before most fit ranges open and a slow one needs the late
  tail, so cropping before looking answered a different question from the one
  the user asked. The single-fit tab now hands the wizard the uncropped dataset
  alongside the range; applying a candidate is unchanged, and where the range
  would start after a detected line has decayed the wizard says so rather than
  silently recommending a fit the range cannot support.
- **Damping in the fingerprint panel.** The peaks table gains a
  "Damping (µs⁻¹)" column and a per-row tooltip carrying the amplitude, phase,
  and Δχ² of a measured line; scan lines are drawn dashed on the FFT plot and
  named in its legend, since the plot is the windowed transform they are
  legitimately absent from; and the fingerprint table lists the damped line's
  frequency, rate, and scan signal-to-noise when one was accepted. A
  click-seeded frequency now carries an envelope too: the same Δχ² test runs at
  the frequency clicked, with the look-elsewhere correction reduced to the
  ladder because the frequency was supplied rather than searched for, so a line
  the blind scan declined can still be measured by naming it.

### Changed

- **The Global Fit Wizard's candidate list for a series is now the union of what
  its runs actually show.** The series portfolio used to be built from the
  *median* fingerprint of the runs plus a half-of-the-runs vote on plain peak
  detection, so a model describing a minority phase of a temperature series —
  the two heavily damped lines below a transition, say — never entered it, and
  the wizard could only recommend a model that fits half the data badly. Phase 1
  now runs the **single-run Fit Wizard** on every run (tiered family screening,
  peak analysis, damped-line scan, peak-seeded multiplet candidates), and the
  series' candidate alphabet is the union of the templates those analyses
  assessed, ordered by what each run chose and capped at 24. A cached single-run
  analysis is reused when it answers the same question — same scope, same
  user-declared frequencies — instead of the old exact-template-list match,
  which no genuine single-run analysis ever satisfied, so every run was
  re-analysed every time. Every run is then scored against every alphabet
  candidate at one **series search resolution** (the smallest rebinning factor
  any run's own analysis chose), warm-started from that run's or a sibling run's
  fitted values, so the information criteria on the series table are mutually
  comparable. That first pass no longer takes the runs one at a time: a few
  analyses run side by side with the host's cores divided between them (each
  one leaves most of a machine idle through its serial detection, pattern and
  gating stages), every analysis after the first starts from the fitted values
  of the nearest run that has already finished, and a candidate whose bare χ²
  on every run already loses to one other candidate's information criterion is
  dropped before the scoring pass — it cannot win a segment under any sharing,
  so the bound costs nothing in answers. Every completion cell starts from a
  fitted answer (its own run's at another binning, or the best sibling run's),
  so it is one attempt, not a ladder. Measured on a synthetic twelve-run series of 8 000-point
  records with three families present, phase 1 went from ~115–139 s to ~73–82 s
  on an eight-core laptop. Phase 1 now also opens **one** worker pool for the
  whole of it — the per-run analyses (refinement included, which used to open a
  second pool inside every analysis) and the completion fits all share it, so
  the per-worker import of the fitting package is paid once for the series
  rather than four times per run, and a run's fan-out can use workers another
  run's serial stages leave idle. A candidate fitted from a neighbour run's
  values now runs that warm start and the plain seed first and climbs the rest
  of the seed ladder only when the two fail to converge or land in different
  minima; a ladder capped at warm plus base reproduced the recommendation at
  roughly a third to a half of the build time, and the top candidates are
  re-fitted from the full ladder regardless. Completion is one task per **cell**
  rather than per run, and a cell re-fitted from the run's *own* values for the
  same model at another binning — the same minimum by construction — is fitted
  once, with no ladder at all. Every task a wizard sends to a worker now carries
  a **fit record** — the fitted arrays and the run's provenance, without the raw
  detector histograms no fit reads — instead of the whole run. On a synthetic
  twelve-run series of fifteen-detector records a completion cell's payload fell
  from ~11 MB to ~0.4 MB and a separable search task from ~130 MB to under
  0.1 MB, halving the wall time of the completion stage. The batch (F–B series)
  fit sends fit records to its workers too: on a synthetic fifteen-detector,
  90 000-bin record a per-run payload fell from ~10.9 MB to ~49 kB, so a
  twenty-nine-run batch ships ~1.4 MB instead of ~315 MB before the first fit
  starts. Which payload a batch builds is now declared rather than guessed — a
  cost factory states through ``needs_histograms`` whether fitting under it reads
  the run's raw counts, so the count-domain (Poisson) cost still receives the
  full record while every time-domain cost gets the record without them.
  Inside a phase the answer is the best
  partition score among the converged candidates — the same per-run BIC
  convention the partition path is totalled with, so a phase cannot pick a
  template by a laxer criterion than the one that then judges the break beside
  it; a gate-clean candidate is preferred only within the search's own
  comparability margin. The gates
  (per-run residual tests and the series-consistency caveats such as a
  parameter changing abruptly along the series) still outrank the criterion
  for the series-wide verdict, where they say the series is not one thing —
  but a phase is homogeneous by construction, and ranking on them first threw
  away a model a thousand criterion units better on a real series because two
  phase angles wrapped between runs. The single-run wizard's pattern-match stage is
  also an order of magnitude cheaper: the envelope banks (F–μ–F, μ–F and
  Kubo–Toyabe templates) were each detrended with a three-parameter curve fit,
  and that model is linear in two of its three parameters, so the detrend is
  now a variable-projection solve over the rate, vectorised across the whole
  bank — and it reaches a minimum the old fit stalled short of on most
  templates. `instrumentation` records `alphabet_size`,
  `series_rebin_factor`, `completion_fits`, `phase1_concurrency`,
  `phase1_warm_seeded` and `alphabet_bound_dropped`. The effort tier now
  narrows that alphabet rather than a
  guessed portfolio; multiplet and pattern-matched candidates are never trimmed.
  The coupled optimisation that follows is now **separable** by default too:
  every effort tier runs the same engine, which takes the all-local assignment
  straight from the per-run fits, ranks every Global/Local sharing pattern with
  a full-covariance surrogate, and walks backward elimination with one warm fit
  per step instead of re-fitting all `2^P` role assignments — `O(P)` coupled
  fits per template where the previous exhaustive wavefront cost `O(2^P)`, with
  no change in the winning assignment (100% verdict agreement against the
  frozen baseline on the harness's case set). The exhaustive wavefront is
  retained behind `search_engine="exhaustive"` as that baseline's referee;
  `tools/global_wizard_harness.py` gains `--engine {separable,exhaustive}`.
  Once a template's elimination walk stops, the flips that justify each
  parameter's role — on a wide template the larger half of the search's coupled
  fits — are no longer fitted one after another inside that template's task.
  Each flip warm-starts from the same winner and reads none of the others, so
  every one of them is now submitted to the worker pool as a task of its own
  and the whole neighbourhood is fitted at once instead of a template at a
  time: with only a handful of templates racing, the pool was otherwise left
  mostly idle through the most expensive stage of the search. The nodes and
  numbers are unchanged (100% agreement with the frozen baseline, on the same
  fit and function-evaluation counts).
  Each of those coupled fits is now solved by a sparse-Jacobian least-squares
  minimiser — `scipy.optimize.least_squares` in bounded trust-region-reflective
  mode, reachable directly as `FitEngine.global_fit(strategy="least_squares")`
  — rather than by Minuit. A coupled fit's Jacobian is arrow-shaped: every
  residual depends on the shared parameters and on exactly one run's local
  ones, so declaring that sparsity lets one finite-difference evaluation
  perturb the same local in every run at once, and the Jacobian costs about a
  run's worth of parameters instead of the whole series'. On a wide node — a
  twelve-run phase, nine free parameters per run, a couple of hundred thousand
  points — this is two orders of magnitude off the previous per-node cost, and
  the equivalent ninety-odd-parameter Minuit problem did not converge at all.
  Fitted values, χ² and uncertainties are the same quantities as before (the
  uncertainties are the Gauss–Newton curvature at the solution, which for a χ²
  cost is Minuit's own `errordef = 1` convention), so no verdict or reported
  number changes.
  A search node no longer carries what only a *drawn* fit needs. The dense
  fitted and component curves and the per-run residual series are the whole
  size of an assessment — tens of megabytes for a twelve-run phase against
  kilobytes for its scores, diagnostics and parameters — and the search visits
  hundreds of nodes per phase and caches every one, which on a long series grew
  the analysis process until the machine swapped and the fit workers spent their
  time waiting on paging rather than fitting. Every node is now scored without
  them (its residual diagnostics, gates and information criteria are computed
  exactly as before, from residuals read during assembly), and the curves are
  built once, on the way out, for the assessments a recommendation actually
  exposes; the same rule applies to the per-run score table's cells. No fitted
  number, verdict or drawn curve changes (100% agreement with the frozen
  baseline).
  The single-run fit wizard now follows the same rule: a build assesses two to
  three dozen candidates across its screening stages and null baselines, and
  only the rows it exposes as its answer — the recommendation and its
  comparable alternatives — keep the dense curves that exist to be drawn, which
  on a synthetic 15-histogram, 9×10⁴-bin record takes one recommendation from
  38 MB pickled to 3 MB and cuts a whole series screening table by the same
  factor. Selecting any other candidate in the wizard's alternatives strip or
  compare table rebuilds that row's curves on a worker thread — identical
  arrays, never on the GUI thread — and draws it as before.

- **Every fit parameter's starting value now comes from one place, and the
  table remembers which values are still starting guesses.** Start values used
  to be assembled differently by each surface — the Single tab, the Batch tab's
  run table, both grouped physics tables and the trend dialog each layered
  their own field, spectrum-peak and grouped overrides over the component
  defaults — and three separate mechanisms then guessed, from the number in the
  cell, whether the user had touched it before re-deriving it for another run.
  `asymmetry.core.fitting.seeding.seed_parameters(model, context)` now answers
  that question once, for every surface: component defaults, then the record's
  own amplitude and background scale, then the run's applied field, then the
  displayed spectrum's peak, then the individual-groups holds. A fresh model on
  the Single tab therefore starts at the record's own scale rather than a
  component's nominal 25 % and a zero background. Each value cell records
  whether it still holds a seed or a value you supplied: selecting another run,
  or changing a batch's members, re-derives every seed and leaves every value
  you typed or fitted exactly as it was — and carrying a form onto another run
  re-derives the values that described the run it came from (`field`, `B_L`,
  the frequency peak) while keeping the rest as your starting guess. Project
  files record this per value (`seeded`); a form saved before this release
  loads as entirely yours, which is the safe reading.

- **Axis limits are now a per-axis Auto/Held policy, shared by every plot
  representation** (time, overlay, stacked/grouped subplots, frequency, and
  the ALC scan). Each axis — X, and Y per subplot in a stacked view — is
  either Auto (it follows the data on every redraw: a run switch, a
  recomputed spectrum, a view-mode change) or Held (it keeps its value across
  all of that). Browsing therefore holds the window by default; **Auto X** /
  **Auto Y** are the explicit way to make an axis follow the data again. A
  zoom or pan now holds only the axis it actually moved — a horizontal zoom
  used to silently turn off **Auto Y** too. Project files remember each
  axis's Auto/Held state and held value (`axis_limits`, schema v18); QSettings
  no longer persists axis limits across sessions, so a project's own saved
  state is the only thing restored.

- **Switching runs in the data browser is roughly twice as fast on
  fine-resolution data, and no longer stalls.** On a 90 000-bin ROOT run a
  selection change cost 150–300 ms on the GUI thread — every switch built
  the error bars through matplotlib's per-point `errorbar` path, rebuilt the
  same run's grouped count domains four times, rebuilt the hidden
  multi-group fit window's FFT-seeded tables, re-bound the leaving run's fit
  form before binding the new one, and every couple of switches paid a
  35–110 ms full garbage collection. Error bars now render through a
  single-path collection (same picture, same legend glyph), the fit-range
  crop is handed out once per run and re-used by every surface, hidden fit
  surfaces only re-bind when they come into view, and the collector is
  settled once after each load instead of running mid-switch
  (`ASYMMETRY_GC_FREEZE=0` restores the old behaviour). The remaining cost
  is the canvas rasterisation itself.

- **The fit wizard now pins the applied longitudinal field `B_L` from the run
  metadata**, the way it already pinned the transverse `field`. `B_L` was
  seeded but deliberately left free "so a miscalibrated magnet cannot wedge the
  fit"; on a zero-field run that reasoning inverted, because the seed only
  applied when the setpoint was truthy and 0 G is not — so `B_L` started
  exactly on its own zero lower bound, where Minuit cannot start it. The rule
  now follows the recorded geometry: a `ZF` label pins `B_L` at 0 whatever
  magnitude the file carries, a longitudinal setpoint pins it at that setpoint,
  a zero magnitude (within 0.1 G) pins 0 in any geometry, and only a transverse
  setpoint or an unrecorded field leaves `B_L` free — seeded then at a small
  positive value clear of the `omega_0 < 0.05 Delta` decoupling window, where
  the Kubo-Toyabe functions use their zero-field form and the objective has no
  gradient in `B_L` at all. On a synthetic zero-field dynamic-Lorentzian-KT
  record the wizard now recommends `Dynamic Lorentzian KT + Constant` where it
  used to fail that candidate with "parameters at limit" and recommend a
  stretched exponential with High confidence; on a 90 000-point two-line
  zero-field record the serial analysis drops from 35 s to 17 s. Pinning also
  makes two candidates reachable at exactly the same free-parameter count —
  with `B_L` pinned at 0, `LongitudinalFieldKT + Constant` *is*
  `StaticGKT_ZF + Constant` — so an exact metric tie is now broken towards the
  model that carries no pinned extra, rather than on template title. The
  Global Fit Wizard's series candidates follow the same policy, so a
  zero-field series no longer carries a free `B_L` per run that each run's
  own screening had already pinned.

- **Dynamic Lorentzian Kubo–Toyabe and dynamic F–μ–F are now exact closed
  forms, and the longitudinal-field Lorentzian line shape is evaluated from a
  closed-form spectral density.** These two components set the fit wizard's
  Stage-2 wall-time floor (~20 s per candidate on a real record, noted as a
  follow-up of the matched-apodisation scan work above). The strong-collision integral
  equation for any static function that is a finite sum of exponentials,
  damped cosines, or `t·e^{-at}` terms is equivalent to a small linear system
  with a rank-one feedback of the observed polarisation, so its solution is a
  sum of exponentials from an eigenproblem: three for the zero-field
  Lorentzian KT (`DynamicLorentzianKT`), seven for `DynamicFmuF`. Both are
  evaluated directly at the requested times, at every fluctuation rate, with
  no integration grid, cache, `tmax`-dependent step, or fast-fluctuation
  branch; the former `ν = 12 MHz` saturation stand-in for the zero-field
  Lorentzian and the Abragam-form crossover for F–μ–F (with its ~1 % seam) are
  gone, and the grid solver's error of up to 5 % at rates above its stability
  ceiling with it. The strong-collision solver remains for the Gaussian
  family and for the Lorentzian in a field, and now sizes its step to resolve
  the Larmor oscillation of the static line shape as well as the collision
  rate. That field line shape, previously a 2400-node quadrature with a
  logarithmic singularity (~1e-3 accuracy, 20–30 ms per evaluation, and a
  fixed 220-node time grid that aliased the oscillation at high field on long
  windows), is now a closed-form spectral density whose zero-field tail and
  `1/W⁴` term are transformed analytically and whose smooth remainder goes
  through one FFT aligned to the integration grid: ~1e-6 accuracy at any
  field, resolved however long the window, in ~0.3–1 ms. A wizard
  `Dynamic Lorentzian KT + Constant` candidate on a 2000-point zero-field
  record fits in 0.3 s instead of 26 s; the original quadrature and the
  scalar Volterra recursion are retained as test references.

- **Every composite model exposes exactly one amplitude per product, however
  the expression was built.** A `CompositeModel` used to name and evaluate
  amplitudes under two regimes chosen by *spelling*, not structure: a flat
  expression shared one `A` per `*`/`/` chain, while a single parenthesis
  anywhere in the expression switched the whole model to a second regime
  that kept every component's own `A`. Typing `(Oscillatory * Exponential) +
  Constant` into the function builder therefore got a redundant `A_2` that
  the flat `Oscillatory * Exponential + Constant` did not, and the fit
  wizard's multiplet templates — which wrap each `Osc × Env` pair in
  parentheses purely for readability — compensated by seeding every
  envelope's amplitude to `1.0` and fixing it, a parameter that reached the
  table, the formula, the LaTeX preview, and every saved project. Amplitude
  naming and evaluation are now both defined on the expression tree the
  serialised form denotes, so parentheses that do not change the tree change
  neither the names nor the values: every product carries exactly one scale,
  in the first factor that can carry one, and a product with a sum factor
  (`(A + B) * C`) takes its scales from the sum's terms instead. A surviving
  `A` is always indexed by its own component (`A_1`, `A_3`), matching the
  flat convention every saved project and wizard template already used. The
  multiplet templates no longer seed or fix an envelope amplitude — the
  parameter does not exist any more — and the function builder now names a
  parenthesised and a flat spelling of the same model identically. A saved
  project, fit-wizard cache, or global-wizard payload written under the old
  two-regime naming folds its per-factor amplitudes onto the surviving
  parameter on load (values multiply, relative uncertainties add in
  quadrature, `fixed` only if every folded entry was); this migration is
  alpha-only and is deleted whole at v1.0 (see `RELEASING.md`).

- **Editing the fit function no longer loses or misplaces the values you already
  typed.** Every host that rebuilds a parameter table after the function
  builder is accepted — the Single tab, the Batch tab's run table and its two
  grouped physics tables, the individual-groups tables, the parameter-trend
  model editor (and its cross-group sibling), and both Simulate dialogs — used
  to key the old table by parameter *name* and reuse whatever still matched.
  Naming is collision-driven, so that was wrong in both directions: adding a
  second `Exponential` to `Exponential + Constant` renames the first one's
  `Lambda` to `Lambda_1`, so the name-keyed carry lost the value outright, and
  inserting a component *before* an existing one shifts every later index
  (`A_2` now names a different component's amplitude), so the value that
  carried landed on the wrong row entirely. A value, Fix state, bound, link
  group, or tie now belongs to the *component instance* that owns it and
  follows that instance wherever the edit moved it, however its parameter is
  now spelled; a component that is genuinely new to the function starts from
  seeded defaults. Two different components sharing a local name (`Linear.m`
  and `Redfield.m`) no longer carries a meaningless value between them either —
  a hand-written exception that reset `Redfield`'s `m` on exactly that
  substitution is gone, because identity-based carrying makes it unnecessary
  for any pair of components, not just that one. Accepting the builder with no
  structural change is now a no-op on every one of these tables; **Reset** (on
  the Single tab) remains the way back to defaults for a parameter that is
  still there.

### Fixed

- **The Global Fit Wizard's role search no longer re-solves the all-local
  answer as one joint problem and no longer times out on a real multi-run
  segment.** The exhaustive wavefront spent most of its 180 s budget
  re-fitting the all-local assignment as a single joint Minuit problem even
  though the per-run pre-screen already held every one of those fits; on an
  11- or 14-run segment it exhausted the budget before finishing even one
  shared-parameter candidate and fell back to reporting no sharing at all. The
  new separable engine assembles the all-local anchor from the pre-screen
  directly and never re-fits it (see the Changed entry above).
- **A sub-threshold or unsamplable residual-FFT peak near Nyquist no longer
  pins a run's analysis — and, through the series minimum, the whole series —
  at full resolution.** The rebin-bandwidth cap that protects a seeded line
  from aliasing used to protect every detected peak, not just the ones
  eligible to seed an oscillatory component; a peak too weak to ever be seeded,
  or with a period under eight native bins that no factor could resolve
  anyway, still forced full resolution for a line no fit could use. The cap
  now follows the same eligibility rule multiplet seeding already uses.
- **A detected line above the analysed record's Nyquist is no longer seeded.**
  Peak detection runs at full bandwidth but a fit runs on the rebinned copy;
  a residual-FFT spike above the *rebinned* record's Nyquist was seeded into a
  multiplet template whose frequency bounds then inverted on the Nyquist
  clamp, and Minuit refused the limit. Lines above the analysed record's own
  Nyquist are now dropped where that record is decided.

- **A parenthesis next to a fraction group made the model refuse to build.**
  `(Oscillatory * (Exponential + Gaussian){frac})`,
  `((Exponential + Gaussian){frac} + Constant)` and
  `(Exponential + (Gaussian + Constant){frac})` all raised
  `ValueError: Invalid parentheses while parsing term ranges`, and
  `((Exponential + Gaussian){frac})` was rejected as having fewer than two
  additive terms — even though every one of them is the same model as the
  spelling without the extra bracket. A composite model found a group's
  additive terms by walking the per-component parenthesis *counts*, which
  assumed the group's own bracket was the only one opening on its first
  component and closing on its last; any other bracket sharing an endpoint
  threw the depth accounting off. Group terms, the model's top-level terms,
  and the brackets the formula and typeset previews print are now all read
  from the expression tree — one parser instead of two — so grouping is
  structural and redundant parentheses change neither parameter names nor
  fitted values. Nested fraction groups and `-` terms inside a group are
  still rejected, with the same messages.

- **The typeset preview showed `a - (b + c)` as `a - b + c`.** Splitting the
  model into typeset terms walked the parenthesis counts and dropped the
  bracket without carrying the leading `-` into it, so the preview disagreed
  with the curve being fitted. The split now comes from the expression tree,
  which pushes the sign down into the bracket, and every term the bracket
  holds is shown subtracted.

- **Auto Y after a zoom, then a run switch, reframed x instead and left the
  data clipped.** A single shared hold flag covered both axes, so releasing
  it by clicking **Auto Y** also re-armed a stale first-paint latch for x: the
  next redraw widened the x axis to the full data span while the
  decimated points stayed clipped to the old, zoomed window. Per-axis Held
  state (above) removes the shared flag and the latch entirely, so **Auto Y**
  now only ever changes y.

- **The Fit Wizard and Global Fit Wizard windows come back to the front when
  their analysis finishes**, instead of staying behind the main window if it
  was clicked meanwhile. Both windows invite you to keep working in the main
  window while the analysis runs, but any click there stacked the main window
  above the wizard, and nothing brought it back — so the finished answer card
  sat hidden until you found the window again. A completed or failed analysis
  now raises and focuses its wizard window; a cancelled run, a superseded
  request, and a hidden or minimised window leave the window order alone.
- **Switching runs after applying a Fit Wizard recommendation hung for
  several seconds, and project files grew by hundreds of megabytes per fitted
  run.** The single-fit form's session snapshot embedded a *serialised* copy
  of the cached wizard analysis, and that snapshot is taken, restored and
  deep-copied several times on every run switch: on a ~90 000-bin run each
  switch cost 3.0–5.4 s (and applying a recommendation 5.5 s) moving a 225 MB
  payload around, most of it full-resolution fitted curves and residuals for
  all 33 assessed candidates. The snapshot now carries the analysis by
  reference and serialises only when a fit slot or project file is written, in
  a compact form (curves sampled to at most 512 points, residual series
  dropped — its summary statistics are stored). The same switch is now back at
  the ~0.1 s baseline, applying a recommendation takes ~0.35 s, and the stored
  cache is 0.9 MB instead of 225 MB. Reopening the wizard on an unchanged run still shows the cached
  result without re-running it, and existing projects load unchanged; the
  only visible difference is that the residual panel of a *cached* result
  restored from a project file now says the residuals were not stored.

- **A Compute FFT issued while the same run's spectrum was still computing
  from the view could report itself finished early, and could cache a
  spectrum computed with superseded settings.** The explicit compute (and the
  overlay's auto-compute) now waits for the in-flight recompute to land and
  re-checks the run afterwards, and a recompute whose settings changed while
  it ran is discarded rather than cached under the new settings.

- **Fitted parameter sets lost the `fixed` flag and the bounds of pinned
  parameters.** `FitEngine` packed a fixed parameter into its result as a bare
  name/value pair, so `FitResult.parameters.free_parameters` counted it as
  free. Every k-penalised information criterion the fit wizard computes was
  therefore too large by 2 per pinned parameter (the wizard carried an explicit
  workaround for the one case that would otherwise have un-pinned a fit
  restart), the single-fit result box reported the wrong `npar`, and applying a
  wizard result in the GUI silently unticked **Fix** and blanked the bounds for
  a parameter the wizard had pinned. Fixed parameters now come back fixed, with
  their bounds, from the single, joint-global, and profiled-global paths. A
  parameter pinned *at* one of its bounds is no longer reported as "at
  bound" — it never moved, so that was never evidence of a railed fit.

- **Junk peaks against the Nyquist edge on finely binned records.** The
  windowed pass reported clusters of spurious lines just below Nyquist on
  records binned at a fraction of a nanosecond. Its Nyquist guard is now
  `max(0.5 × resolution, 2 % of Nyquist)`, which removes them without touching
  conventionally binned data.
- **A conventional slow line lost against the DC hump.** On a finely binned
  record a 0.69 MHz transverse-field precession sits only ~20 bins above DC
  even though it is many resolution elements away from it, and the local noise
  floor's running median — spanning 5 % of the spectrum — filled nearly half
  its window with copies of the DC bin, the largest value in the spectrum. The
  floor beside DC therefore read a high percentile of its neighbourhood rather
  than its median, and the line's signal-to-noise collapsed below the gate:
  measured on a synthetic 0.69 MHz line, floor 2953 against a global 1098, and
  no peak reported at all. The running median now pads by reflection, filling
  the window with the spectrum's own low-frequency bins; the same line is found
  at 0.6864 MHz. Pre-existing, and not specific to the new scan — the scan
  rightly declines a line at `f/λ ≈ 0.4`, so the windowed pass is its only
  detector.
- **A fit that stopped on the optimiser's own call limit is now continued.**
  Migrad reports a call-limited fit as a failure even when it was still
  descending on usable parameters; such a fit is restarted from where it
  stopped (up to twice) rather than discarded, so a rich candidate is not
  ranked on a truncated search.

- **The published documentation site stopped rebuilding on every push to
  `main`.** `FitEngine` raised iminuit's "starting value(s) are required"
  whenever it was handed a parameter set with every parameter fixed, tied, or
  a link follower — the `global_fit_wizard_result` screenshot scenario hit
  this on the Ag LF-KT decoupling series, where the wizard's local-only
  refinement stage holds every Global parameter fixed while unlocking only
  the Local ones; on the zero-field run `B_L` was already pinned from run
  metadata, so that run's parameter set came out entirely fixed and
  `global_fit`'s block-separable path handed Minuit nothing to search. A
  fully-fixed parameter set is a legitimate, well-defined fit by
  construction: the objective is deterministic at the given values, so
  evaluating it once *is* the fit. `FitEngine` now packs a valid, successful
  result directly in that case instead of calling Minuit, on the per-dataset
  path that both `fit` and the block-separable `global_fit` use. `Docs Build and Deploy` had
  been red on every push to `main` since the `B_L` pinning change above; it
  is green again. Making the scenario render its documented answer card
  exposed two more defects behind the same pinning change. `global_fit`
  decided whether a Global parameter was free, and what value a fixed one
  held, from the *first* dataset alone; a parameter pinned on that dataset
  only (`B_L` at 0 on the zero-field run of a decoupling series) was silently
  dropped from the fit and forced to the pinned value on every run. A Global
  parameter is now free when any dataset leaves it free, and each dataset's
  own pin still wins for that dataset's result. And the fit wizard's free
  `B_L` seed ignored a recorded field magnitude whenever the run's geometry
  was unconfirmed (no direction or state metadata), falling back to a
  width-derived guess; an unconfirmed run is not known to be transverse, so
  the recorded setpoint is now the seed (still free), with a confirmed
  transverse-field run excluded as before.

## [0.17.1] - 2026-08-03

### Fixed

- **15-histogram GPS ROOT files loaded with duplicate transverse groups.** The
  loader's default grouping kept the hardware-combined `Up`/`Down`/`Right`/`Left`
  counters (detector IDs 3–6) as their own groups *alongside* the merged
  `_B`/`_F` halves (IDs 7–14), producing near-duplicate "Up"/"Up 2"-style pairs
  — eleven groups from one run, overflowing the Detector Layout editor's
  eight-slot grid and breaking the NeXus grouping round-trip, where a detector
  cannot belong to two groups. The combined counters are separate electronics
  roads that track the summed halves — and the combined counter on whichever
  cryostat port carries the Mobile detector silently folds `Mob-RL`'s counts
  in, so the split halves are the cleaner analysis view as well as the one
  shared with the 11-histogram era.
  `RootLoader` now leaves a standalone combined counter ungrouped by default
  whenever both halves of its pair are present, so a 15-histogram file loads
  with the same seven groups (`Forw`, `Back`, `Up`, `Down`, `Right`, `Left`,
  `Mob-RL`) as the 11-histogram 2026-era export, with detectors 3–6 still
  loaded and individually selectable. `GPS-RD15` (`_build_gps_combined_and_subdetectors`)
  is realigned to match: its presets now group the halves (`Up = (7, 8)`,
  `Down = (9, 10)`, `Right = (11, 12)`, `Left = (13, 14)`), and the combined
  counters and `Mob-RL` stay ungrouped but selectable. Runs loaded before this
  change will not co-add with runs loaded after it until regrouped, since the
  co-add compatibility check includes group names; saved `.asymp` projects are
  unaffected, because a stored grouping override or profile takes precedence
  over the loader default.

## [0.17.0] - 2026-08-03

### Added

- **The fit wizard now sees heavily damped oscillations, blind.** An
  oscillation whose envelope dies in the first tens or hundreds of nanoseconds
  lives entirely in the leading fraction of the record, and every symmetric
  apodisation window is zero at the first sample — so both of the wizard's
  seeding FFTs deleted exactly the region such a line occupies. A damped-cosine
  recommendation was therefore only reachable by handing the wizard the
  frequencies through `user_frequencies_mhz`; run blind, it would recommend a
  Kubo-Toyabe or a multi-rate relaxation and never offer a precession candidate
  at all. `analyze_dataset_peaks` now runs a second, **unwindowed early-window
  pass** over a short ladder of leading crops of the SNR-truncated record
  (`analyze_early_window_peaks`), each first-order detrended and each carrying
  its own honest `resolution_mhz = 1/T_crop`. Its lines are merged into the
  peak set (`merge_early_peaks`) under an explicit policy: the windowed pass
  wins any collision within the coarser of the two resolutions, because for a
  line it can see at all its frequency estimate is the better one, so
  early-pass peaks are only ever *additions*; SNRs are never compared across
  passes; and `max_peaks` survives the merge with two slots reserved for early
  additions, so a full windowed peak set cannot starve the pass that exists to
  see what it cannot. Peaks carry `source="early_fft"` and the crop that found
  them (`DetectedPeak.crop_us`), appear in the wizard's peaks table, are drawn
  on the FFT plot with a dotted marker (that plot is the *windowed* transform,
  so the line is legitimately not visible under its own marker), and never
  reach the Burg cross-check — Burg is unreliable on short damped windows and
  would veto exactly the lines this pass exists to find. The wizard consumes
  them exactly as it consumes user frequencies: the fingerprint carries the
  candidate (`damped_line_frequency_mhz` / `_snr` / `_crop_us`) so precession
  is no longer gated *off* by a windowed view that cannot contain the line, and
  the crop supplies the envelope rate — without which the true damping sat
  outside the fit's own `Lambda` bounds, the blind guess being a slope over the
  leading 5 % of the record, which on such a signal measures the slow tail. The
  threshold admitting an early-pass line is derived against that pass's own
  null rather than inherited: across 1400 draws of pure noise, relaxing tails
  without oscillation, and conventional narrow lines it contributes zero peaks,
  while a damped line is found in 40/40 draws at envelope rates from 2 to
  100 µs⁻¹. Beyond roughly 120 µs⁻¹ the line is not recoverable at any crop and
  no damped-cosine candidate is offered — a documented limit, not a silent
  failure.
- **Transform a bare `(t, A, σ)` triple: `fft_arrays()`,
  `fft_complex_arrays()`, `prepare_fft_arrays()`.** Every Fourier entry point
  took a `MuonDataset`, so transforming a curve that is not a dataset's default
  reduction — a custom detector pairing, a detrended or background-corrected
  export, a residual, a hand-built model curve — meant synthesising a dataset to
  carry it, the same construction `FitEngine.fit_arrays` exists to remove on the
  fitting side. The three new front doors match `fft_asymmetry`,
  `fft_complex_asymmetry` and `prepare_fft_time_signal` keyword for keyword
  (`window`, `padding_factor`, `t_min`/`t_max`, `phase_degrees`,
  `t0_offset_us`, `subtract_average_signal`, `filter_start_us`,
  `filter_time_constant_us`, `fractional`, `amplitude_calibration`,
  `diagnostics`) and share their entire implementation: the array-consuming body
  of the preprocessing was extracted into one internal core, both paths crop
  through one seam, and the spectral half (padding, coherent-gain calibration,
  phase rotation, diagnostics stamp) is likewise one core. Equivalence is exact
  and pinned by test with no tolerance — identical frequencies, real part,
  magnitude and complex spectrum across every kwarg combination worth testing.
  `error` is optional on the array path (the error-weighted average subtraction
  and fractional baseline fall back to their unweighted forms without it), and
  the array path validates what a dataset would otherwise have carried
  implicitly, raising `ValueError` naming both the offending array and the entry
  point for a non-1-D shape, a length mismatch, empty input, non-finite values,
  or a crop that leaves no points. The dataset front doors keep their signatures
  and behaviour. The FFT is scale-linear — percent in, percent-scaled spectrum
  out — and the new reference section says so, cross-linking "Asymmetry units
  across the API".
- **Remove a trend, not just a mean, before the FFT: `detrend=`.**
  `subtract_average_signal` removes a constant, which is the wrong baseline for
  a signal that relaxes across the record: the trend it leaves behind dumps
  power into the low-frequency bins, where it can swamp a genuine line. The new
  `detrend=` argument on the shared prepare core — so it reaches the dataset and
  array front doors alike — takes `None` (today's behaviour, unchanged), an
  integer polynomial order `0`–`3` fitted **error-weighted** to the cropped,
  post-fractional signal, or a callable `f(time) -> baseline` subtracted
  verbatim so a caller can remove a slow model fitted elsewhere. It is applied
  *instead of* the mean subtraction rather than after it, since a fitted
  polynomial subsumes the mean; `subtract_average_signal` therefore now defaults
  to `None` meaning "the historical `True`, unless `detrend` takes over", and
  passing `detrend=` together with an explicit `subtract_average_signal=True`
  raises rather than guessing an order for the two. Orders above 3 are rejected:
  a polynomial flexible enough to follow the oscillation removes *it* rather
  than the trend it rides on.
- **Reconstruct MaxEnt from count arrays: `maxent_from_counts()`.** MaxEnt fits
  a forward model of the raw detector counts — weighting every bin by its own
  Poisson error and carrying a phase, amplitude and background per detector
  group — so it needs a `Run`'s histograms, and an asymmetry curve has already
  destroyed exactly those statistics. That boundary was real but undocumented,
  and there was no supported way to drive the algorithm from counts that are not
  inside a `Run` (a re-grouped detector sum, a simulation, counts reconstructed
  from an export): only the low-level `MaxEntInput` / `MaxEntGroupInput` /
  `run_cycles` path. `maxent_from_counts(counts, config, bin_width_us=…,
  t0_bin=…, field_gauss=…, alpha=…, group_names=…, run_number=…)` takes per-group
  count arrays (a mapping or a sequence) plus exactly the count-domain
  calibration the arrays cannot carry; everything else stays in `MaxEntConfig`,
  which is already the algorithm's configuration object. `σ = √N` is derived
  from the counts and deliberately not overridable — a σ that is not the
  counting error breaks the algorithm's premise. It shares `maxent`'s whole
  implementation: the per-group normalisation, interior exclusion, frequency
  window, phase seeding and pulse response moved into one core behind a
  `GroupCountSignal` seam, and the auto-steering and frequency-window resolvers
  now take the field value rather than reaching into a `Run`. The same counts
  therefore give the same spectrum, pinned bit for bit by test across time
  windows, binning, exclusions, the automatic window, group selection, phase
  seeding, a non-zero t0 bin and ZF/LF mode. `build_maxent_input_from_counts` is
  exported alongside it, and the docs and both docstrings now state plainly that
  there is no asymmetry-domain MaxEnt and point asymmetry-curve callers at
  `fft_arrays`.
- **Fit a bare `(t, A, σ)` triple: `FitEngine.fit_arrays()`.** `FitEngine.fit`
  only accepted a `MuonDataset`, so fitting a curve that is not a dataset's
  default reduction — a custom detector pairing, a background-corrected export,
  a hand-assembled model curve — meant smuggling arrays through
  `dataclasses.replace(ds, time=…, asymmetry=…, error=…)`, which requires having
  some dataset to clone and puts every use one slip away from mismatched errors
  or scales. The new `fit_arrays(time, asymmetry, error, model_fn, parameters,
  …)` takes exactly the same keyword arguments as `fit`
  (`t_min`/`t_max`/`method`/`minos`/`cost_factory`/`migrad_kwargs`/
  `frequency_offsets`/`error_oversampling`/`cancel_callback`) and shares its
  entire implementation: the array-consuming body of `fit` was extracted into one
  internal core, and both front doors clip their window through one seam, so the
  paths cannot drift. Equivalence is exact and pinned by test — same parameter
  values, uncertainties, covariance, χ², dof and residuals, with no tolerance.
  `fit` keeps its signature and behaviour unchanged. Unlike `fit`, `fit_arrays`
  validates what a dataset would otherwise have carried implicitly and raises
  `ValueError` with a message naming the offending array for a non-1-D shape, a
  length mismatch, empty input, non-finite values, or a `t_min`/`t_max` window
  that leaves no points. One documented difference: bare arrays carry no run
  metadata, so the advisory fixed-frequency guard (which needs `field`) cannot
  run on that path, while the percent-versus-fraction scale guard does.
- **Asymmetry units are now explicit across the API.** The library carries two
  internally-consistent asymmetry scales — the dimensionless fraction
  `A ∈ [-1, 1]` returned by `compute_asymmetry`, `binned_fb_asymmetry` and
  `integrate_asymmetry`, and percent (0–100) held by `MuonDataset.asymmetry`,
  `reduce_grouped_asymmetry` and every built-in model's `A0` — but nothing at a
  call site said which was which, making a mix-up a silent factor of 100 that
  reads as a plausible result (a 20 % amplitude reported as 0.2 %). A new
  `asymmetry.core.transform.units` module names the distinction: an
  `AsymmetryUnit` enum (`FRACTION`/`PERCENT`) with `ASYMMETRY_FRACTION` /
  `ASYMMETRY_PERCENT` aliases, `PERCENT_PER_FRACTION`, and the
  `convert_asymmetry` / `to_percent` / `to_fraction` helpers, all re-exported from
  `asymmetry.core.transform`. Deliberately two members and no "automatic" one: a
  scale is a property of the producing function, not something to infer from
  magnitude. The two result containers on opposite sides of the divide now record
  their scale — `GroupedAsymmetryReduction.units` (always percent) and
  `FieldScan.units` (fraction for a scan from `build_field_scan`) — defaulted to
  the current truth, so no existing return value or caller changes. Every
  asymmetry-valued public function across `core.transform` and `core.fitting` now
  states its scale on the first line of its `Returns`, including the ones that are
  deliberately scale-*preserving* (`rebin`, `integrate_curve`,
  `differentiate_scan`, the RRF demodulation) rather than fixed to one unit, and a
  new reference page, "Asymmetry units across the API", is the whole map with a
  per-function table. Pinned by tests that assert the exact scale of each surface
  on one synthetic pair whose asymmetry is exactly 0.2.

- **GPS 15-histogram ROOT layout (`GPS-RD15`) and validated preset
  resolution.** 2022-era GPS MusrRoot exports carry *both* views of the same
  events — the six combined counters (`Forw, Back, Up, Down, Right, Left`)
  *and* the eight `_B`/`_F` half-counters plus the mobile detector, 15
  histograms in all, with the combined counters being the t0-aligned sums of
  their halves (the mobile detector arriving inside whichever transverse
  counter's cryostat port it occupies). A new `GPS-RD15` layout joins the GPS
  variant family (shared display name "GPS"): its presets group the combined
  counters only — the same transverse ids as the 6-detector BIN layout — since
  adding the halves would double-count, while ids 7–15 stay individually
  selectable for custom groupings. Detection (`detect_instrument` /
  `_gps_variant` / `variant_for_histograms`) now distinguishes all three GPS
  exports, count-first with a most-specific-first label fallback. A new public
  helper `preset_grouping_for_run(layout, preset_name, n_histograms=…,
  labels=…)` is the supported way to turn a layout preset into a concrete
  grouping: it validates the layout against the run's histogram count and
  labels first and raises the new `PresetLayoutMismatchError` on mismatch,
  with `layout_detector_labels()` exposing the layout's per-id label
  expectations. The PSI loader routes its on-load default presets through it.
- **Arbitrary per-group synthetic signals and a continuous octant-ring
  template.** `asymmetry.core.simulate.simulate_signal_run()` synthesises a
  run from a caller-supplied `a_g(t)` per detector group — a callable or an
  array pre-sampled exactly on the group's post-t0 grid, not just a
  registered fit model — with an optional per-group background
  (`background_per_bin` as a `group_id -> counts/bin` mapping) and a hard
  failure instead of a silent floor when a signal would drive the expected
  counts negative (`expected_counts()`'s new `on_negative_expected="raise"`).
  A new built-in template, `"ideal_continuous_ring8"`
  (`BUILTIN_TEMPLATES`), supplies an 8-group, 45°-spaced continuous-source
  ring — the geometry ingredient for PSI HAL-9500-style high-transverse-field
  data — recording each group's azimuth for `group_azimuths_deg()` to read
  back; `build_builtin_template()` gained `n_bins`/`bin_width_us`/`t0_bin`
  overrides so any built-in's binning can be resized from a script without a
  bespoke `InstrumentTemplate`.
- **Component resolution / identifiability diagnostic for composite fits.**
  New `asymmetry.core.fitting.resolution.assess_component_resolution()` judges
  every relaxation-rate parameter of a fitted composite model against the window
  the data can actually resolve: two-sided, so a branch railed past the binning
  (1/e time inside the leading bins) and one collapsed slower than the fit window
  (degenerate with a free baseline) are both caught. The verdict is taken over
  the Δχ² ≤ 1 neighbourhood rather than the point estimate — a point-estimate
  rule gives optimiser-dependent answers on a flat ridge — which yields a third,
  honest outcome, `undetermined`, distinct from resolved and railed. The
  neighbourhood is probed by pinning each rate just outside the edge and
  re-fitting, or taken from multistart solutions the caller already has. The fit
  wizard runs it on every candidate carrying two or more rates and disqualifies
  those that fail, so ranked tables no longer reward an extra component that only
  buys χ². Reported from a downstream continuous-source ZF/LF analysis, which had
  to hand-roll the rule twice.
- **Effort tiers now buy a cheaper global-fit-wizard screen.** `effort_tier=` on
  `build_global_fit_wizard_screening_recommendation()` (and on
  `build_or_complete_single_fit_wizard_recommendations_for_global_portfolio()`)
  trims the screened candidate portfolio: `LOW` and `BALANCED` drop the
  numerically expensive Kubo-Toyabe candidates and cap the portfolio, while
  `THOROUGH`/`EXHAUSTIVE` — the default — screen everything exactly as before.
  Pattern-matched candidates are never dropped, and whatever is skipped is logged
  and recorded in `instrumentation["screening_skipped_template_keys"]`. On a
  synthetic 14-dataset series that had not returned inside a 40-minute cap, `LOW`
  now returns in ~2 s and `BALANCED` in ~20 s.
- **Standard timing instrumentation for both wizards.** New
  `asymmetry.core.fitting.wizard_timing`. Passing an `instrumentation` dict to
  `build_fit_wizard_recommendation()` or
  `build_global_fit_wizard_screening_recommendation()` fills in a `"timing"`
  block with wall-clock, CPU seconds (this process **and** its reaped pool
  workers) and a per-stage breakdown; a new `stage_callback=` receives
  `WizardStageProgress` events as each stage starts, advances and ends. A caller
  can now tell a slow run from a hung one, and time out on absence of progress,
  without reading the child process tree's CPU out of `/proc`.
- **Convergence-quality flags on wizard candidates.** After ranking, the top few
  candidates are re-fitted with the full seed ladder; the better fit is the one
  reported and the χ² gained is recorded as
  `CandidateAssessment.refinement_delta_chi_squared`, with `under_converged` set
  past one χ² unit — the measured statement that a ranking was search-limited.
  `refine_top_candidates=0` disables the pass.

- **Background-aware uncertainty for the ratio α estimate.**
  `estimate_alpha_detailed(method="ratio", ...)` takes a new optional
  `subtracted_background=` (a `SubtractedBackground`), and
  `corrected_grouped_counts` now carries the constant level it removed plus that
  level's standard error, exposed as
  `CorrectedGroupedCounts.subtracted_background()`. Feed one to the other and the
  reported σ_α accounts for the subtraction; the grouping window's α card does
  this automatically. Reported from a downstream continuous-source ZF/TF
  analysis, where the ratio σ on a late, low-counts window came out roughly a
  factor of two small.

### Fixed

- **The published documentation gets its GUI screenshots back.** Every docs
  deploy since 2026-07-18 shipped only the first two or three screenshots. The
  capture driver runs scenarios alphabetically under
  `QT_QPA_PLATFORM=offscreen`, and `alpha_calibration_dialog` ends by closing a
  `GroupingDialog` whose `closeEvent` runs the unsaved-changes guard — a modal
  `QMessageBox.question("Discard changes", …)` that the α estimate had made
  reachable. Offscreen nobody can answer it, so the process blocked there until
  the 8-minute watchdog hard-exited, and the ~44 scenarios sorting after it were
  never written. The capture harness now wraps the whole run in
  `auto_dismiss_modals()`: inside a capture, every `QMessageBox` answers
  immediately with its default (most dismissive) button and logs one
  `[screenshots] auto-dismissed modal: …` line, so any future scenario that
  trips a dirty-state guard degrades to a log line instead of a dead build. The
  two calibration scenarios additionally discard their draft explicitly before
  closing — `beta_calibration_dialog` turned out to carry the identical latent
  hang.

- **An apodisation window that deletes the early-time signal now says so.** The
  `"hann"` and `"cosine"` windows are symmetric tapers: exactly zero at the
  first sample, rising as `(t/T)²`. They are for late-time / narrow-line work,
  and on a heavily damped oscillation — lifetime a small fraction of the record
  — they multiply away the entire signal, so a line that is many standard
  deviations significant with no window reads as flat noise with one. Nothing
  warned about this, and `suggest_matched_apodisation` cannot detect it because
  it reasons from the spectrum only and so sees an envelope that is already
  dead. The shared FFT prepare core now measures, after apodisation, what share
  of the pre-window error-weighted power lies in the leading 15 % of the record
  and what share of that the window keeps; when the power is concentrated early
  (≥ 75 %) *and* the window removes most of it (keeps ≤ 20 %) it raises the new
  `ApodisationEarlySignalWarning`, naming both numbers and both alternatives —
  `window="none"` with a crop, or the exponential (`"lorentzian"`) filter at
  `filter_time_constant_us ≈ 1/λ`, which is weight-1 at `t = 0` and is the
  matched apodisation for a Lorentzian line. No returned value changes, and the
  guard reaches the dataset and array paths alike because it lives in the core
  they share. It measures power **above the noise floor** — `|s/σ|²` minus the
  expectation noise alone would produce — not raw power. That matters for more
  than robustness: raw power carries a `+1` per bin from noise, so the pedestal,
  and with it the dilution of the concentration ratio, grew with however finely
  the record happened to be binned, and the same data could pass or fail the test
  purely on its binning. Subtracting the noise expectation removes that
  dependence (a real signal's excess is invariant under rebinning), and the
  verdict is now measured to be identical across a sixteenfold binning sweep for
  both firing and non-firing cases. Because individual bins can fall below the
  noise expectation, the total can be consistent with zero; a significance gate
  (`4√(2n)`, the χ²₁ fluctuation scale) then makes the guard report
  **`"insufficient_statistics"`** — a third verdict state, distinct from a
  confident `"clear"` — rather than reading a ratio off a sum indistinguishable
  from noise. `EarlySignalApodisationLoss` gains `verdict`, `excess_power` and
  `significance_floor`, with `triggered` and `assessable` as derived properties.
  Pure noise now fires 0 times in 1500 draws across three binnings, all correctly
  reported as unassessable, and the per-bin signal-to-noise floor drops from ~8 to
  ~3.5. The test is applied **twice** — once to the signal's own excess and once
  to the excess left after a slow baseline is subtracted — and fires if either
  pass does. The second pass is what makes the guard work on real data: an
  ordered-state record is never a bare damped cosine, its oscillation rides on a
  slowly relaxing tail (the powder tail) whose residual curvature no constant or
  low-order baseline removal takes out, and that tail's power spreads across the
  record and *dilutes* the concentration statistic. A record whose taper had kept
  a ten-thousandth of the oscillatory content still measured 0.41 on the
  whole-signal statistic and stayed silent; on the high-passed one it measures
  0.998. The slow baseline is an error-weighted moving mean, kernel-width the
  early window, **odd-padded** at both ends: with a truncated kernel the mean at
  the first sample is the mean of the following half-kernel, a systematic
  `slope · k/4` error landing inside the early window that made a plain straight
  line — no curvature at all — leave a residual concentrated 80 % early and trip
  the guard. The high-passed pass is skipped entirely when its residual carries
  under the significance gate, so subtraction dust can never decide. That
  padding anchors on a locally fitted intercept rather than the endpoint sample:
  reflecting about one noisy sample doubled its variance into the whole pad and,
  when that sample sat on an oscillation peak, amplified the line's apparent
  power by 2.7×. The thresholds come from a synthetic study documented and pinned in the tests: the
  binding constraints are the exponential filter, which keeps ~½ of the early
  power at the matched `τ = 1/λ` and a third even at `τ = 0.5/λ` and must not trip
  the warning it is recommended by, and realistic `1/σ²` error growth, which
  tilts the concentration statistic to 0.43 on an *undamped* record before any
  damping at all. Noise sensitivity improves as a side effect, from a per-bin
  peak SNR of ~16 to ~3.5, and no longer depends on whether a tail is present.
  One limit is documented rather than papered over: a weak, heavily damped line
  on a finely binned record can be clearly visible in an unwindowed spectrum — the
  FFT sums it coherently, gaining √N — while carrying too little excess power for
  any time-domain statistic to judge. The guard reports insufficient statistics
  there, and the docs say plainly that its silence is not an assurance.
  Every apodisation-adjacent docstring and the Fourier reference page now
  separate the weight-1-at-`t = 0` filters from the tapers and state the failure
  mode concretely, and `suggest_matched_apodisation` carries the caveat that it
  cannot see a dead time-domain envelope. The fit wizard's and peak detector's
  internal seeding FFTs suppress the warning — the window there is theirs, not
  the user's — and now go through `fft_arrays` instead of synthesising a
  dataset.

- **`mu_relaxation_from_amplitude` documented `reference_amplitude` as a
  "fraction".** The code has always pinned `A_Mu` on the percent scale — it is
  normally handed `MuRelaxationSeriesResult.shared_amplitude`, which is percent —
  so the wording invited a factor-100 seeding error. Documentation only; no
  behaviour change.
- **A percent-scale ALC scan was built into a fraction-scale container.**
  `MainWindow._alc_display_scan` multiplies by 100 and so returns a percent-scale
  `FieldScan`, unlike every `build_field_scan` result. It now declares
  `units=ASYMMETRY_PERCENT` (as do the derivative slice and
  `fit_scan_baseline`, which carry their input's units through) rather than
  inheriting the field's fraction default and misreporting itself. No numbers
  change.
- **Pre-t0 background windows were not trimmed to whole accelerator periods for
  core-API callers.** `apply_grouped_background_correction`,
  `corrected_grouped_counts` and `reduce_grouped_asymmetry` took a `facility`
  string defaulting to `""` — which means "no facility, no beam-period trimming",
  silently. The GUI reads the label off the run metadata and passes it, so GUI and
  script reductions of the same PSI or TRIUMF run quietly disagreed. The default
  is now `None`, meaning *derive it from the data*: the two reduction functions
  take a new `metadata=` argument (they receive histograms rather than a run, so
  they cannot fetch it themselves) and resolve the label through the new
  `transform.resolve_facility()`, which is now the one place that resolution
  lives — the four duplicated `metadata.get("facility", metadata.get("instrument",
  …))` expressions across the core and GUI call it instead. `facility=""` stays
  available as the deliberate opt-out and any non-empty string still overrides, so
  every existing call site is unchanged.
- **`fit_fb_alpha` converged cleanly on a spurious minimum when `N0` was seeded
  generically.** The right `N0` is a per-run count level, and a caller driving the
  forward/backward count fit directly — as you must to free the muon lifetime,
  which `estimate_beta_detailed` does not expose — had no way to know it: only the
  β-calibration wrapper's private first-good-bin seeder did. With a generic seed
  the fit did not fail but walked to a tiny α with a compensating amplitude
  balance and reported it as converged, with credible errors. `N0` may now be
  **omitted**, or given the new `count_domain.SEED_FROM_DATA` sentinel, and is
  then seeded from the fit window's own counts (first positive bin lifted back to
  t = 0 — the same rule the wrapper used, which now relies on it too). A fixed
  `N0` is never overruled. Because that spurious minimum is a genuine minimum, a
  converged fit is additionally checked against the data: α within a factor of
  three of the window's forward/backward count ratio, and `N0·√α` within two
  decades of the observed count level at t = 0. A violation returns
  `success=False` with a message naming the discrepancy — also appended to each
  group result's `warnings` — instead of a clean-looking convergence, and
  `estimate_beta_detailed` now passes that message through rather than reporting
  "did not converge". Neither check applies to a parameter the caller fixed.
- **`estimate_alpha_detailed(method="general")` reported a badly wrong alpha as a
  good one.** The closed-form flatness solution assumes the counts decay at
  exactly τ_µ, and the two-window equation cannot tell a detector imbalance from
  counts that decay slightly faster or slower — so an effective lifetime a few
  tenths of a per cent off τ_µ (pile-up rejection, or a marginally
  over-subtracted background) was absorbed entirely into alpha and returned with
  `ok=True` and a small bootstrap error. A 0.5 % lifetime error shifts alpha by
  10 % at a 20 % asymmetry and by tens of per cent on weakly asymmetric data. The
  solution is now gated on the flatness it assumes: flatness is re-tested across
  eight equal-statistics sub-windows *with alpha re-freed* (testing the trend at
  the solved alpha does not work — the solver's own two-window condition cancels
  exactly that trend), and what survives is read back as an effective lifetime. A
  deviation above 0.15 % that is resolved at 2.5σ now returns `ok=False` naming the
  deviation and pointing at the count ratio on a fully depolarised window.
  `objective_value`, previously `None` for this method, carries the flatness χ²
  either way. The reported alpha is unchanged for data that passes. Reported from
  a downstream continuous-source analysis where the method returned 2.4× and
  1.14× the true balance, silently.
- **15-histogram GPS ROOT exports were silently mis-grouped.**
  `_labels_match_gps_subdetectors` matched on the presence of the half-counter
  labels alone, so the 15-histogram export (which carries the combined *and*
  half-counter labels) resolved to the 11-detector `GPS-RD` layout — whose
  positional detector ids mean different counters. Its
  `Spin-rotated (B+U/F+D)` preset then summed the **Down** counter into the
  "up" group (and Right/Left into the backward group) with no error and a
  plausible-looking asymmetry. The sub-detector matcher now requires the
  combined transverse labels to be *absent*, the 15-histogram export resolves
  to the new `GPS-RD15` layout, and applying a preset from a layout that does
  not describe the run raises `PresetLayoutMismatchError` instead of grouping
  wrongly (see Added).
- **PSI temperature-log sidecars: three bugs that silently lost or mismatched
  `.mon` files.** (1) Sidecar names are zero-padded (`run_0534.mon`), but the
  matcher compared filename text against the unpadded run number with a
  digit-boundary guard, so the leading `0` blocked every run below the padding
  width — runs under 1000 never found their logs. Matching is now numeric, so
  padded and unpadded spellings agree while `run_1554.mon` still stays clear of
  run 554, and where a name carries an explicit `run` token only the digits
  attached to it count, so variant suffixes (`run_0534_2nd.mon`,
  `run_0534_variox0.mon`) can no longer masquerade as runs 2 and 0. (2) The MDU
  reader never looked for sidecars at all, so `.mdu` runs lost their temperature
  logs outright; it now runs the same discovery and merge as the BIN reader.
  (3) PSI run numbers restart each beam period, so a `tlog` directory can retain
  a same-numbered sidecar — matching even in its own `Start of Run` line — from
  an earlier experiment. Each candidate's start timestamp is now cross-checked
  against the run's started/stopped window with a week of slack; a sidecar
  outside it is rejected and listed with its reason in the new
  `psi_temperature_log_rejected` metadata, rather than loading another
  experiment's temperatures under this run's name.
- **Global fit wizard: phase-1 screening used a fraction of the host.** The
  per-dataset single-fit tables — independent, minutes-long, CPU-bound jobs —
  were capped at four workers regardless of core count, so a 14-dataset series on
  a large machine ran at well under one core while looking stalled. The cap is
  now the host's core count (the wavefront's `_MAX_TEMPLATE_WORKERS` cap sizes
  template-level fan-out and never applied here); measured utilisation on a
  14-dataset synthetic series went from ~0.65 cores to ~12.
- **Longitudinal-field Lorentzian Kubo-Toyabe evaluation was ~1.6× slower than
  needed.** The line-shape kernel — the dominant cost of any wizard candidate
  carrying a dynamic Lorentzian KT, and ~88 % of screening CPU on a broad
  zero-field scope — computed `sin`/`cos` over its full (frequency × time) grid
  four times per call instead of twice, and re-derived the inverse powers of `t`
  each time. Fused into one pass per integration limit; results are unchanged to
  floating-point round-off.
- **A global-fit-wizard screen that scored nothing looked exactly like one that
  scored everything.** Screening always returns `recommended_key=None` by
  design, and the summary said the same thing whether every candidate had been
  ranked or none could be scored at all — so a caller reading `recommended_key`
  proceeded silently with an empty selection. The summary now names how many
  candidates scored and which ranks first, and states plainly when a screen
  failed, with the per-candidate causes.
- **Global fit wizard: screening could not be interrupted and looked hung.**
  Each phase-1 per-run single-fit table is a minutes-long job, and the drain
  that collected them blocked on completion without polling `cancel_callback`,
  then tore the pool down with a *blocking* shutdown — so neither Cancel nor
  Ctrl-C returned control, and a caller that gave up and killed the process left
  the spawn workers orphaned. `build_global_fit_wizard_screening_recommendation`
  now polls cancel while it waits, force-kills the pool on cancel/error/Ctrl-C,
  logs each completed table so the stage visibly advances, and no longer starts
  more workers than the host has cores.
- **Unguarded scripts no longer crash or re-run themselves in the fit wizards.**
  Under `spawn`, every worker re-imports the caller's `__main__`, so a script
  with no `if __name__ == "__main__":` guard re-ran its whole body in each worker
  — either tripping multiprocessing's bootstrap `RuntimeError` or silently
  repeating the analysis N times over. The shared pool helper now detects that
  (and the nested re-import that would cascade), degrades to serial execution,
  and warns once with `SpawnUnsafeWarning` naming the fix. `max_workers=1` is
  now guaranteed never to start a worker process.

### Changed

- **Seeding parity: the fit wizard's seed ladder now scales with a candidate's
  rate dimensionality.** Every Stage-2 family previously got the same fixed seed
  count, which covers a one-rate family's whole search space but a vanishing
  slice of a three-rate family's — so multi-component candidates were
  systematically compared at shallower effective depth than the simpler models
  they were being ranked against. The budget now grows with the number of
  relaxation rates, and the extra seeds are wider rate *separations* (the
  mixture ladder spans up to a 50× ratio, was 3×), because every other seed
  variant scales all rates by the same factor and therefore leaves the rate
  separation — the dimension a multi-component fit exists to determine —
  unexplored.
- **The ratio α uncertainty is now a closed-form propagation, not a bootstrap.**
  It is exact for a ratio of window sums, deterministic, and is the only form
  that can carry a background subtracted before the call. On unsubtracted counts
  it agrees with the previous bootstrap (α·√(1/ΣF + 1/ΣB)); `n_bootstrap=0` still
  suppresses `alpha_error`. Passing `subtracted_background=` with any method
  other than `"ratio"` raises `ValueError`.

- **Faster dynamic Kubo–Toyabe fits.** The strong-collision Volterra solver
  behind the dynamic Gaussian/Lorentzian KT components now solves its
  trapezoidal discretisation as a blocked lower-triangular Toeplitz system
  (FFT cross-block coupling, dense within-block triangular solve) instead of an
  O(n²) Python recursion. On a 20001-point grid this is a >20× speedup at
  machine-precision equivalence, removing the model layer's hottest inner loop
  as a bottleneck during fits where ν or the width are free.
- **Substantially faster vortex-lattice lineshape fits.** `R(t)` for the
  superconducting vortex-lattice components (`VortexLattice`,
  `VortexLatticePowder`) was the characteristic function of the cached `p(B)`
  histogram evaluated as an `n_bins × N_t` complex-exponential matrix — millions
  of `exp` calls rebuilt on *every* model evaluation, because the histogram
  cache keys on λ and a minimiser's line search therefore misses it on
  essentially every call. The bin centres a `np.histogram` returns are uniform,
  so the sum factors into a carrier times a polynomial in `exp(iγΔt)`, which is
  now evaluated as a chirp z-transform on a uniform time axis and as a Horner
  recurrence on any other. Results are unchanged to machine precision (pinned at
  1e-10 against the retained pre-optimisation definition over powder and
  single-crystal cases, scalar/empty/short/long/log-spaced/offset time axes, and
  the degenerate no-lattice case), fitted λ_ab is identical, and peak memory for
  the evaluation drops from `O(n_bins·N_t)` to `O(N_t)`.
- **Parallel block-separable asymmetry series fit.** An F-B asymmetry batch with
  independent (`as_provided`) seeding is embarrassingly parallel — each run is a
  self-contained minimisation — so `fit_asymmetry_series` now fans the per-run
  fits across a spawn-based process pool (the GUI auto-sizes it to the host's CPU
  count), matching the grouped-series solver. Results are byte-identical to the
  sequential path regardless of worker count; a pool that cannot start or an
  unpicklable model/cost transparently falls back to the sequential loop. `chain`
  seeding stays sequential (each run warm-starts from the previous good run with
  trend-based reseeding), and a cancel tears the pool down immediately without
  leaving orphaned workers.

## [0.16.0] - 2026-07-24

### Added

- **Data-driven β estimator.** The β (asymmetry balance) card's "Measure from
  run" section can now fit β from a weak-TF calibration run instead of only
  entering it by hand. **Count fit (recommended)** — the endorsed protocol
  in the [beta calibration reference](https://benhuddart.github.io/asymmetry/reference/data_reduction/beta_calibration.html) — fits the
  forward and backward count histograms simultaneously with a single β free
  on the backward amplitude, and reports the fitted α and the α–β correlation
  alongside it; **Single-histogram ratio** instead fits each side
  independently and forms β̂ = Â₀,b/Â₀,f, a statistically weaker but
  independent cross-check. **Apply β** records `calibrated` provenance
  (method, source run, uncertainty) exactly like α, with an **Also update α**
  affordance to also apply the fitted α (stamped `count_fit` for both
  protocols); a fitted β outside the typical 0.5–1.5 range is flagged in the
  result row, and a calibrated β goes stale — amber banner, "· stale" chip
  suffix — when the deadtime or background corrections change afterwards.

## [0.15.0] - 2026-07-19

### Added

- **β (asymmetry balance) correction.** The Corrections column gains a fourth,
  steel-blue **β (asymmetry balance)** card porting musrfit's asymmetry-fit
  (fit type 2) beta — the intrinsic-asymmetry ratio β = A₀,b/A₀,f — applied
  with α as A = (F − αB)/(βF + αB) with exact Poisson errors. β is a fixed
  user-entered scalar (default 1 = the standard formula; the key is only
  persisted when it departs from 1, so existing projects and profiles are
  untouched), gets its own pipeline chip and a **β = 1** compare ghost in the
  preview, and is scalar-only: in vector (per-projection) mode the card hides
  and reductions stay at β = 1. A data-driven β estimate — equivalently a
  fittable β in the count-domain F/B fit — is deferred
  in this release; see the [current beta calibration protocol](https://benhuddart.github.io/asymmetry/reference/data_reduction/beta_calibration.html).
- **Multiple grouping profiles per project, with explicit run assignment.**
  Several grouping profiles per instrument can now be in concurrent use —
  typically one per sample, each with its own background, α, and deadtime
  settings — with every run assigned to one profile and reduced under it.
  One profile per instrument is the ★ **default for new runs**; a "Default
  for new runs" checkbox moves it, and saving a profile no longer steals it.
  The Grouping window's scope panel tags each run **follows <profile>** and
  gains an **Assign to ▸** control; applying a profile reaches only the runs
  following it. Profiles can be **renamed in place** (every run's assignment
  follows) and **deleted** (assigned runs move to a profile you choose; the
  last profile of an instrument cannot be deleted). Every non-default
  profile carries a stored **identity colour**, worn consistently by its
  runs' numbers in the Data Browser (tooltip names the profile), the scope
  rows, the editing strip, and the selector swatches — the ★ default stays
  plain black, so colour reads as "off the default" — and the browser's
  **Assign Grouping Profile** context menu makes reassignment a two-click
  action. A released run now records the **base profile** Reattach returns
  it to, named in its ⊗ tooltip. Project schema v17: every dataset records
  its assigned profile; older projects migrate automatically, and
  single-profile projects behave exactly as before.

## [0.14.0] - 2026-07-18

### Added

- **A unified Corrections column in the Grouping window.** The deadtime,
  background and α-calibration modal dialogs are retired: every correction is
  now edited inline, and everything α — the value, its provenance, the
  staleness warning, and the calibration controls (per-projection table in
  vector mode) — lives together in one place. Each correction is a
  collapsible **card** with a live status header ("Deadtime · off",
  "α · 1.2692 · Diamagnetic (TF)"), opening expanded when its stage is active;
  the deadtime card adapts to its mode (the per-detector table appears only
  when it is editable, capped at six rows). Each stage wears an identity
  colour — teal for deadtime, violet for background, red for α — shared
  between its card's stripe and its chip in the **pipeline strip**
  (``Deadtime → group → Background → α``) that heads the editor and makes the
  reduction order visible.
- **Interactive correction compares in the grouping preview.** Focusing a
  stage (via its pipeline chip, or the ◀/▶ **compare pager** above the
  preview) overlays a ghost of the reduction *without* that stage — α = 1 for
  the α compare, which also reports the residual baseline ⟨A⟩ — behind the
  as-reduced curve, plus a compound **Compare vs raw (uncorrected)** view.
  The solid curve is always the full configured reduction and alone sets the
  y-axis, so an off-scale "before" (an uncorrected run can reach ~10⁷ %) can
  never crush the real curve; comparing never changes what Apply writes. When
  a calibrated α goes stale (deadtime/background changed since it was
  measured), the α chip flags **" · stale"** and the α card carries the
  warning banner.
- **Pan, zoom and home controls on the grouping preview**, with a user-chosen
  view preserved across the live redraws until Home restores the automatic
  scale.
- **F−B asymmetry as a Fourier signal source.** The Fourier panel's `FFT Phase
  Mode` section gains a `Signal source` choice: the default `Grouped average`
  (averages each detector group's own lifetime-corrected FFT) or the new
  `F−B asymmetry`, which transforms the run's forward−backward asymmetry
  curve directly — the same signal the time-domain plot shows, with the same
  grouping and α (`GroupSpectrumConfig.signal_source="fb_asymmetry"`; deadtime
  correction is not applied on this path, matching the time-domain plot). For
  a single forward/backward detector pair this gives markedly better
  peak-to-floor contrast than averaging every detector group — roughly 5× on
  a real GPS zero-field run where the grouped average buried the line under
  the other groups' baselines. The `Groups` include/phase table is inert (and
  disabled) in F−B mode, and the resulting spectrum is labelled `<run> F−B` so
  overlays distinguish the source.
- **Pinned frequency-panel annotations that survive a replot.** The frequency
  `PlotPanel` gains `set_custom_x_axis_label(text)` and
  `add_persistent_frequency_marker(freq_mhz, label)` /
  `clear_persistent_frequency_markers()`. A replot clears the axis and
  recomputes the x-axis label, so a bespoke label or Fourier line marker (ν₁,
  ν₂, A_µ, γ_μ·B) drawn straight onto the axis was wiped by the show-time
  render; pinned decorations are now recreated on every render and persist.
- **MaxEnt data-derived phase seeding.** New `Seed phases from data` toggle
  (on by default; `MaxEntConfig.auto_phase_seed`) estimates each group's
  starting phase from a σ²-weighted lock-in at the strongest line inside the
  frequency window (pulse-shape aware). The ±4°/cycle phase refinement can
  never reach the ~90°/45° geometric offsets of real multi-group rings from an
  all-zero start, so unseeded groups previously either poisoned χ² or muted
  themselves out of the joint fit. Hand-editing a phase in the Groups table or
  clicking **Use fitted phases** unticks the toggle so the table drives.
- **MaxEnt workload auto-steering.** New `Auto workload steering` toggle (on
  by default; `MaxEntConfig.auto_steer`, resolver exposed as
  `resolve_maxent_auto_steering(run, config)`) sizes workload settings the
  user left unset to the run: binning is raised until the post-binning Nyquist
  clears the frequency window with margin (only when the window is known from
  the field or explicit bounds — never on data-windowed ZF runs), very large
  post-binning grids get an end-time cap, and the scripting API's default
  spectrum length stops growing with the raw bin count. A raw 389k-bin HiFi
  `.mdu` run that previously implied a ~2¹⁹-point spectrum over 389k time
  points (days of compute, guaranteed workload warning) now reconstructs its
  813 MHz line out of the box in ~2–3 minutes. Explicit values always win;
  the result metadata records what was steered under `auto_steer_applied`.

### Changed

- **The Grouping window's right pane is tabless.** The former "Grouping and
  timing" / "Corrections" tabs are now two side-by-side columns under the
  pipeline strip, with the shared live preview pinned below both — everything
  is visible at once at the new 1220×680 default size, with no scrolling in
  either axis. The preset selector moved to the left column above the group
  table it seeds, the editing-target strip moved into the top row, and on
  windows too small to show everything a compact pill names the sections
  hidden below the fold and scrolls to them on click. The transverse-field
  grouping nudge banner is retired from this window (the Detector Layout
  editor keeps its own copy, including preselecting the recommended preset).
- **The "Large MaxEnt calculation" warning no longer blocks headless
  sessions.** Offscreen/minimal-platform sessions (CI, screenshot scenarios,
  scripted driving) have no user to dismiss the modal, so the warning is
  written to the log panel and the calculation proceeds; setting
  `ASYMMETRY_SUPPRESS_WORKLOAD_WARNING` does the same on a visible display.
  The interactive dialog now also points at `Auto workload steering`.

### Fixed

- **Calibrated α provenance no longer silently degrades to "manual".** The
  recorded full-precision estimate was compared against the six-decimal
  rounded α spin with a near-exact tolerance, so every genuine (non-round)
  calibration immediately read as a hand edit — silently dropping the
  "calibrated" provenance from the profile (including what is saved into
  ``.asymp`` projects) and disabling the staleness warning. Provenance is now
  compared at the spin's display precision, so saved projects keep the
  calibration method, source run and uncertainty, and the staleness warning
  fires when it should.
- The deadtime summary now reports "Deadtime saturates the t=0 correction —
  value too large." instead of a meaningless huge percentage when the
  configured deadtime saturates the correction.
- Zooming the grouping preview could strand it on a garbage view when a
  transient reduction error landed mid-inspection; the chosen view is now
  stored explicitly and survives error/empty redraws.
- **Alpha is now estimated on deadtime- and background-corrected counts.**
  Previously the detector-balance α was estimated from the *raw* grouped counts,
  while the reduction it feeds applies deadtime correction and background
  subtraction first — so a calibrated α balanced the totals and could leave the
  reduced weak-TF asymmetry off-centre once the background was subtracted. Both
  the interactive **Estimate α** dialog and the per-run alpha policy now build
  their forward/backward spectra through the same corrected pipeline the
  reduction uses (deadtime → grouping → background subtraction), for all three
  estimators (diamagnetic, general, count ratio) and including the reference-run
  background mode. The calibration dialog reports which corrections the estimate
  reflects and warns, in amber, when a requested correction could not be applied
  to the selected run — so a flattened "after" curve never misrepresents a
  calibration the reduction will not reproduce. Current contract:
  [alpha calibration](https://benhuddart.github.io/asymmetry/reference/data_reduction/alpha_calibration.html).
- **Toggling the frequency Overlay checkbox off and back on no longer
  discards a manually-set view window.** The overlay's re-render always
  auto-ranged the axes because switching between the multi-run overlay and
  the single active run reads as brand-new plotted content to the panel's
  first-paint framing. `MainWindow` now remembers the view just before
  leaving an active overlay and restores it when the same combination of
  runs is re-overlaid; a genuinely different run selection still auto-frames.
- **MaxEnt no longer diverges on real long-window TF data.** Three compounding
  engine defects made out-of-the-box reconstructions of e.g. MUSR forward/back
  TF runs collapse into spiky noise with χ² rising from cycle 1 (χ²/N ≈ 8000 on
  a real 400 G vortex-lattice run): (1) the per-group normalisation baseline
  was a plain mean of the lifetime-corrected counts, which the exp-amplified
  late-time Poisson tail inflates several-fold — it is now the 1/σ²-weighted
  mean, pinned to the high-statistics bins; (2) the per-cycle nuisance
  amplitude fit clipped at a floor of 0.01 in units where the correct
  amplitude is ~`A·Δν` (often 10–100× *below* the floor), forcing an oversized
  model oscillation that the solver could only fight by decohering the
  spectrum — the floor is now far below any physical value; (3) the nuisance
  amplitude/background regression and phase scan were unweighted, letting the
  junk tail dominate — both are now σ-weighted, consistent with the χ² the
  cycles minimise. The same run now converges to χ²/N ≈ 1.0 with the peak on
  the vortex line, full range, no manual steering.
- **A converged-but-flagged single fit is no longer silently un-plotted.** When
  the minimiser reaches a usable minimum but flags it (`success=False` — for
  example a degenerate additive baseline at low field), the single-fit panel
  now draws the fit curve **greyed** (via the preview overlay) and explains the
  flag, instead of showing only "Fit failed" and drawing nothing. The fit is
  still not recorded — *Add to Series* and the pull diagnostic stay disabled —
  so the user refines the seeds/bounds/model and refits to keep it. A genuine
  failure (no minimum) still reports "Fit failed" as before.
- **Both periods of a two-period run survive in the data browser.**
  `select_period()` now hands each period a distinct encoded run-number key
  (the same scheme the loader's 3+-period path already uses), so adding both
  the red and green period of one run no longer collapses them under the
  shared source run number. The friendly `run/period` label and the true
  `source_run_number` are preserved in metadata.
- **Weak-TF α-calibration runs are recognised from the structured field-state
  code.** `classify_tf_calibration_run` now also treats an explicit
  `field_state`/`magnetic_field_state` of `TF` as transverse evidence (and
  `LF`/`ZF` as a veto), so a run whose loader recorded the state code but left
  `field_direction`/`field` unset is still highlighted in the calibration-run
  dropdown.

## [0.13.0] - 2026-07-14

### Added

- **Unit-area (field-distribution) FFT display.** A new *Unit area (field
  distribution)* option in the Fourier panel's FFT settings presents a
  magnitude-family spectrum as a field distribution `p(ν)` that integrates to
  one: the noise floor is fitted (a σ-clipped block median) and subtracted, and
  the residual is normalised to unit area over the full frequency range
  (range-independent by construction). A significance guard refuses the
  normalisation for a pure-noise spectrum, keeping the calibrated scale and
  noting why. Applies to the Magnitude, (Power)^1/2 and Power displays. The
  displayed density follows the x-axis unit: in a field view the curve, its
  error band, fit overlays, and the y view window carry the constant dν/dB
  Jacobian — labelled `p(B) (1/G)` / `(1/T)` and integrating to one per
  displayed unit — and exports name the y column per unit (`density_per_G`
  etc.).
- **Field-shift axes for the frequency view.** A new **Axis:** selector above
  the spectrum offers three x-axis modes that genuinely transform the plotted
  data: **Absolute** (today's measured frequency/field), **Shift (x − x₀)** (each
  spectrum minus its reference field, in MHz / G / T), and **Relative shift
  (ppm)** ((x − x₀)/x₀ × 10⁶, dimensionless). A companion **Ref.:** selector
  chooses the reference: **Run field** (the default) shifts each spectrum by
  *its own* applied field, so transverse-field runs measured at different fields
  overlay aligned at zero shift and a paramagnetic/Knight shift between them
  reads at a glance; **Common** shifts every spectrum by a shared, editable Gauss
  value. A run with no field metadata is drawn untransformed with a logged note
  rather than dropped. The plotted axis, tick labels, x-limit boxes, framing,
  the γ_μ·B marker, the moments/fit-range overlays, and the GLE/text export all
  follow the selected mode; shift/ppm exports name their x-column (`shift_G`,
  `relative_shift_ppm`, …) and always keep the canonical `frequency_MHz` column
  alongside.

### Changed

- **FFT amplitudes are now calibrated to fractional asymmetry in percent.** The
  grouped FFT previously plotted raw, unnormalised count-scale amplitudes whose
  height depended on the counting statistics, the length of the time window, and
  the apodisation. The spectrum is now put on a fractional footing (each group's
  signal divided by its error-weighted baseline) and coherent-gain corrected
  (`× 2/Σw`), so a pure cosine of fractional asymmetry amplitude *A* peaks at
  `100·A` — invariant to count level, window length, apodisation choice, and
  zero padding. Y-axis labels read `(%)` (`(%²)` for Power); a relaxing line
  reads below `100·A` because damping trades peak height for area. Spectra
  computed before this change are flagged stale so they recompute onto the new
  scale.
- **The frequency toolbar's "X relative to ref. field" checkbox is replaced by
  the Axis/Ref. selectors above.** The old checkbox only offset the x-limit
  entry boxes while leaving the plotted curve and ticks in absolute units, so
  spectra measured at different fields could not be aligned; the new shift axes
  transform the data itself. Saved projects that had the old flag on migrate to
  **Shift (x − x₀)** about a **Common** reference (schema v16). Per-mode x-limit
  view stashes from the retired flag are ephemeral and are discarded on load;
  the fresh view reframes cleanly.
- **The Fourier panel's "Compute FFT" is now selection-scoped, replacing
  "Apply to selection."** The old secondary button copied the active run's
  already-computed recipe onto the other selected runs, so a setting changed
  after the last **Compute FFT** was silently left out, it recomputed each
  target synchronously on the GUI thread, and it never re-rendered the view —
  nothing visibly happened. There is now ONE compute action: **Compute FFT**
  computes every run selected in the Data Browser (the active run alone when
  nothing else is selected), and its label shows the scope before you click —
  "Compute FFT (3 runs)" for a three-run selection. Every target's
  configuration is read from the panel as it stands right now: the Groups
  table's enabled groups apply to every run in the selection (intersected
  with each run's own available groups, and each target's stored Groups
  table is updated to match), while phases stay per-run. The whole selection
  computes asynchronously, and on completion the workspace switches to the
  frequency view and renders the result (the overlay, when Overlay mode is
  on). A new banner also flags when
  an active overlay mixes spectra computed under different settings,
  independent of the existing out-of-date indicator. The MaxEnt panel's
  "Apply to selection" is unchanged.

### Fixed

- **Matched-apodisation "Suggest from data" now finds lines buried below the
  raw noise floor.** `suggest_matched_apodisation` only ever matched a filter
  to the dominant *raw* peak of the unapodised power spectrum, so a genuinely
  present line whose late-time noise is amplified by the lifetime correction
  (an un-windowed, deadtime-corrected record) stayed below that threshold and
  the suggester reported "No clear line to match — leave apodisation off" —
  precisely the advice that kept the line invisible. Detection is now
  two-stage: the existing raw-prominence check runs first and behaves exactly
  as before when it fires, and only when it fails does a new fallback smooth
  the power spectrum across a range of candidate linewidths and keep the
  width with the highest robust (median/MAD, peak-excluded) signal-to-noise.
  The scanned widths are anchored to the spectrum's real frequency resolution
  (from the caller, or otherwise estimated from the spectrum's own
  autocorrelation) rather than the zero-padded display grid, so the scan
  cannot smooth within a single resolution element and mistake a heavily
  padded spectrum's padding-correlated noise for a line. The smoothing
  kernel's own width is deconvolved from the measured linewidth
  (linearly for Lorentzian, in quadrature for Gaussian) before it is used to
  derive the matched time constant, and the existing resolution-limited guard
  now applies to that deconvolved width.
- **Bundled gleplot bumped to v1.6.1.** The in-app GLE figure editor's live
  preview failed ("GLE error" on the `data` line) on exported figures whose
  sidecar data files are named from a leading run number (e.g.
  `20_main.dat`): gleplot's parser split a digit-led filename after the
  digits and looked for a truncated file. gleplot v1.6.1 parses unquoted
  filenames with digits, hyphens, or path separators correctly; the `gle`
  extra now pins that tag so packaged builds carry the fix.
- **Plot limits no longer reset themselves on the frequency view.** Computing
  or recomputing a spectrum could silently reframe the plot: a same-run
  recompute reset the vertical zoom (only the horizontal window was kept),
  browsing onto a run with no spectrum forfeited a typed window, the first FFT
  overwrote its own freshly framed view with the pre-compute defaults, and a
  pan/zoom gesture — unlike typing — was not treated as a deliberate view
  choice, so it was reframed away on the next redraw. A recompute now never
  reframes; only a genuine content change (a different run, domain, or view
  mode) reframes, and never once you have chosen a window by typing or by
  pan/zoom. The same latching protects the time-domain view, so a zoomed
  time-domain window survives run switches too. Toggling **Auto X** or **Auto
  Y** on remains the explicit "always follow the data" escape hatch and now
  releases any manual lock. On the frequency view **Auto X** frames the
  spectrum sensibly (the dominant line / field-derived window) instead of
  snapping to the full Nyquist span.
- **Frequency-view (FFT/MaxEnt) GLE and text export now mirror the screen.**
  Exporting a frequency-domain spectrum reused the time-domain export path
  verbatim, so the output was wrong in several ways: the axis window was taken
  raw from the display-unit toolbar fields but applied to canonical-MHz data
  (a Tesla-mode export produced a meaningless sliver), the axes were labelled
  `Time (µs)` / `Asymmetry (%)`, and the spectrum was drawn with the
  time-domain error-bar dots. The export now mirrors the on-screen render: x
  data and the exported window are in the current display unit (MHz / Field G /
  Field T, or a reference shift — see the *Field-shift axes* addition above), the
  axis titles are the real spectrum labels, and the spectrum draws as a
  piecewise-linear line (no GLE spline, which overshoots on sharp resonance
  lines) plus a light shaded ±1σ band (omitted when the spectrum has no
  per-point errors). The
  `.dat` sidecars are self-describing — columns are named in the header, the
  canonical `frequency_MHz` axis is kept as a trailing column whenever the
  display unit differs, and a `START OF FOURIER INFORMATION` block records the
  display mode, apodisation/zero-pad settings, axis mode, and reference field.
  The text export's *Limit to current x-range* now filters
  on the display-unit column, and digit-led sidecar filenames (a bare run
  number like `20`) are prefixed with `run_` so the gleplot editor's parser
  accepts them. Time-domain exports are unchanged.
- **Zooming or panning no longer fights the Auto X / Auto Y toggles.** With
  **Auto X** or **Auto Y** active, a rubber-band zoom or pan used to snap
  straight back to the full data extent, because the next redraw re-applied
  the still-active auto-scaling. An interactive zoom/pan now turns off both
  toggles — the same way typing a limit value already did — so the framing you
  dragged to is kept (and, per the entry above, held across run switches until
  you re-enable Auto X/Y).

## [0.12.1] - 2026-07-13

### Fixed

- **macOS app build restored.** The v0.12.0 macOS DMG build failed because
  pyhdf 0.11.7 published its macOS wheels with a `macosx_26_0` platform tag
  (requiring macOS 26), so the build runner fell back to a source build that
  needs the HDF4 C headers. The build constraints now cap `pyhdf<0.11.7`
  until upstream ships wheels installable on older macOS; no analysis
  behaviour changes. (v0.12.0 itself shipped no binaries — this release
  carries the identical feature set plus this fix.)

## [0.12.0] - 2026-07-13

### Fixed

- **PSI MusrRoot files with the new TDirectory-based header layout.** ROOT
  files written with musrfit's TDirectory-based `RunHeader` layout (PSI's 2026
  FLAME DAQ; musrfit ≥ 2025, now the canonical MusrRoot spec) now parse
  correctly — run title, run number, sample, temperature, field, time
  resolution, and short detector names with per-detector time-zero/good-bin
  ranges are read from the header instead of falling back to filename or
  histogram-title guesses. Legacy TFolder-based MusrRoot and pre-2011 LEM ROOT
  files are unaffected. Instrument strings are now matched case-insensitively,
  since the new DAQ writes the lowercase `flame` instrument name.
- **Startup crash loop from a NaN saved plot range.** If a session ever
  persisted a non-finite axis limit (e.g. `plot/freq_y_min = nan`) to the
  application settings at shutdown, every subsequent launch replayed it into
  Matplotlib's `set_ylim` and crashed before the window appeared, with no way
  to recover short of hand-editing the settings store. Non-finite values are
  now rejected at all three layers: the axis-limit fields refuse a NaN
  (`setValue(nan)` keeps the last good value; NaN previously slipped straight
  through min/max clamping), shutdown skips persisting a limit set containing
  a non-finite value, and startup falls back to the per-axis default for any
  non-finite entry already in the settings — so existing poisoned settings
  recover on the next launch.
- **Fit-range spinboxes now commit a programmatically set value.** Setting a
  fit-range field's value in code (e.g. from a scripted/automated scenario)
  used to update only the field's display while the fit kept running over the
  old range — the range is owned by the plot panel, and a bare `setValue`
  never reached it. The Single and Batch (and grouped multi-group) fit-range
  fields now push a driven `setValue` through to the plot's fit range exactly
  as a typed entry does, while the plot→field display mirror stays silent (no
  feedback loop). Interactive editing (type + Return / focus-out) was already
  correct and is unchanged.

### Added

- **RunSummary captured as provenance for PSI MusrRoot files.** The free-text
  `RunSummary` block in the new TDirectory-based header — a block musrfit
  itself does not read — is now attached verbatim to loaded runs as
  `metadata["musrroot_run_summary"]`.
- **Per-axis transforms in the parameter-trending panel.** A collapsible
  **Axis transforms** section (below the Y-parameter list) applies a transform
  to either the X or Y axis — `None`, `1/x  (reciprocal)`, `x²  (square)`,
  `ln x`, `log₁₀ x`, `√x`, or a `Custom…` single-variable expression — so the
  bread-and-butter µSR linearisations are drawable in-app: **Redfield**
  (`1/λ` vs `(µ₀H)²`) and **Arrhenius** (`ln λ` vs `1/T`). The transform feeds
  the trend fit as well as the plot, so a `Linear` Model Fit over transformed
  axes *is* the Redfield/Arrhenius line, with error bars propagated and slope
  and intercept read from the model-fit dialog. It is distinct from (and
  guarded against compounding with) the `log` axis-scale checkboxes.
  Documented in *Reference ▸ Parameter trending ▸ Axis transforms*.
- **Multi-series overlay in the parameter-trending panel.** Shift-clicking more
  than one series pill now overlays those series on the plot (colour = series,
  with a legend), so `σ(T)` at two applied fields, or the same observable across
  two samples, can be compared directly instead of one series at a time. A
  second selected parameter takes a distinct marker shape; the twin-axis layout
  is reserved for a single series. Documented in *Reference ▸ Parameter trending
  ▸ Overlaying several series*.
- **First-class `Quadratic` trend model.** The Model-Fit catalogue gains a plain
  parabola `c0 + c1*x + c2*x²` on every axis, so a steering-curve minimum (or any
  gentle curvature a `Linear` cannot match) no longer needs a `Polynomial` with
  its higher coefficients pinned to zero.
- **Optional CUDA GPU backend for the MaxEnt engine (scripting API).**
  `MaxEntConfig(backend="cuda")` runs the projection kernels on an NVIDIA GPU
  via CuPy instead of NumPy — measured ~160x faster than the CPU path at
  large workloads (16384 time bins x 2^20 spectrum points) on an RTX 3080 —
  or `backend="auto"` prefers the GPU and falls back to NumPy silently when
  one is unavailable. The default remains `"numpy"`, bit-for-bit identical to
  the historical CPU path; the GPU path is float64-only and agrees with it to
  solver tolerance, not bit-for-bit. Install with `pip install
  "asymmetry[gpu]"` (CUDA-13 wheel; `cupy-cuda12x` on CUDA-12 systems). A
  resumed MaxEnt state survives a backend switch. The GUI is unchanged and
  always uses the default CPU backend. Documented in *Reference ▸ Fourier
  analysis ▸ Maximum entropy method ▸ GPU acceleration (optional)*.

## [0.11.0] - 2026-07-11

### Fixed

- **Custom-column labels on the frequency (FFT / MaxEnt) view.** Choosing a
  custom data-browser column — such as an **Angle (°)** field — as the plot
  **Label** now relabels the overlaid Fourier spectra instead of falling back
  to `<run> Average`. The special Angle column (a bare `angle` id rather than a
  `custom:…` id) is recognised as a custom column, and averaged spectra — which
  carry no inline `custom_fields` of their own — resolve the value from the
  run's stored custom columns by run number. The selection also survives a
  project reload. The time-domain and frequency views keep independent
  **Label** choices.
- **Overlaid plots no longer collapse under a tall legend.** With many overlaid
  traces (e.g. a 20+ spectrum angle scan) on a short, wide plot pane, the tall
  legend could drive the layout to shrink the axes to a thin band, squashing
  the plot. The legend is now kept out of the layout solver, so it overlaps the
  plot area (as it already did when there was room) while the axes keep their
  full height.
- **Good-frame count for legacy ISIS HDF4 / NeXus-v1 files.** The NeXus loader
  now reads the good-frame count from `instrument/beam` (`frames_period` per
  period, falling back to `frames_good` / `frames`) when a file carries no
  top-level `good_frames` / `goodfrm` — as ISIS HDF4 originals (e.g. HiFi runs)
  do. Previously `good_frames` silently defaulted to `1.0`, which made the
  file/grouping non-paralyzable deadtime correction overstate the per-frame
  rate by ~5 orders of magnitude and blow up the corrected counts (a ZF fit's
  χ²/dof jumped from ~2 to ~185). The correction is now a benign sub-percent
  adjustment. The same beam fallback applies to the v2 read path.

### Added

- **Data groups are now the vehicle for batch and global fits.** A group owns
  the fit series run over it: choose **Fit this group…** from a data group's
  context menu to bind the fit dock's Batch tab to that group, then untick
  members in the new **Batch members** list to exclude a run from *this*
  analysis without removing it from the group. A series' effective membership
  now tracks its group's live membership (minus its own exclusions) rather
  than a fixed snapshot; when the group changes after a fit, the series'
  trend pill grows a **⚠** ("Membership changed since last fit — re-run to
  refresh.") until it is re-run. Re-running a group-bound series replaces its
  previous results in place. Documented in *Reference ▸ GUI usage ▸ Data
  groups* and *Reference ▸ Parameter trending ▸ Group-bound series and
  staleness*.
- **A run can belong to more than one data group.** **Send to Group** now
  always adds a membership rather than moving the run out of whatever group
  it was already in, so the same run can sit in, say, both a field scan and a
  temperature scan. A run's extra memberships render as marked copy rows
  (①, ② …) beneath its primary one, with an **Also in:** tooltip naming the
  others; selecting any copy reaches the same underlying dataset once, so
  plotting, fitting, and co-add never double-count it. Removing a run's
  primary membership promotes its earliest remaining copy.
- **Ad-hoc batch fits auto-create a data group.** Running a batch or global
  fit over a selection that is not already bound to a group mints (or, for an
  identical run set, reuses) a group named from the run range, e.g. "Runs
  1001–1010", so every recorded batch series has an explicit owner. These
  auto-created groups paint in a red-grey tint, distinct from the blue used
  for groups you name yourself; renaming an auto-created group promotes it to
  an ordinary (blue) group.
- **Ungrouping a group with recorded fits now asks what to do with them.**
  Choosing **Ungroup** on a group that owns fit series opens a prompt to
  **Keep fits** (the series become standalone, frozen analyses) or
  **Delete fits** (remove the group and its series together), with the option
  to cancel.
- **Waterfall display mode for overlaid plots.** A new **Waterfall** checkbox
  next to **Overlay** on both the time-domain and frequency-domain plot
  panels stacks each overlaid trace vertically by a uniform `i * Δ` offset so
  closely-spaced curves stay cleanly resolved. Δ is automatic (1.4× the
  median robust per-trace span, measured over the displayed x-range) unless
  a manual value is entered in the
  adjacent offset field (blank = automatic). Time-domain waterfalls draw a
  faint baseline hairline at each trace's shifted zero; frequency-domain
  waterfalls do not. GLE and plain-text exports mirror the on-screen offsets
  and record a `waterfall offset:` header so the raw values stay recoverable.
  The setting persists in the project file (schema v14). Documented in
  *Reference ▸ GUI usage ▸ Waterfall stacking*.

### Changed

- **Single-tab carry-forward is now refresh-unless-fitted.** Previously,
  selecting a new run always carried forward whatever the form was last
  showing, so a hand-edited draft could silently leak onto an unrelated run.
  Now, a run with a recorded fit result (its own single fit, or its role as a
  batch/global member) is *protected* and always restores exactly that
  fitted state; every other run *refreshes* from the session's most recently
  fitted function instead (with field-dependent parameters such as ``B_L``
  reseeded for the newly-selected run), replacing anything it was showing
  before. A results-box message ("Model carried from run *N* — not fitted
  for this run") makes a carried-forward form impossible to mistake for a
  real fit of the displayed run. Documented in *Reference ▸ GUI usage ▸
  Carrying a model forward between runs*.
- **Project schema v15: data groups and fit series are unified.** Each data
  group gains a ``kind`` (``"user"``/``"auto"``); each run-membered fit
  series gains a structural ``group_id``, per-series
  ``excluded_run_numbers``, and a ``last_fitted_members`` snapshot. Existing
  v14 projects migrate automatically and tolerantly: a series resolves
  ``group_id`` from its old provenance-only ``source_group_id`` only when
  that group still exists in the project, and a group-less series migrates
  to a frozen, standalone analysis rather than sprouting a group nobody
  created. Detector-group (multi-group) series are unaffected. See
  *Reference ▸ Project files* for the field-by-field detail.

### Removed

- **"Share with Group" is gone from the Single tab and the grouped fit
  surface.** It used to copy the current single-fit function and seeds onto
  every other member of the same group, unconditionally overwriting whatever
  they held — including a run that had already been fitted. That behaviour
  is superseded by the carry-forward rework above: a fitted run is now
  always protected from being overwritten, and every unfitted run already
  refreshes automatically from the most recent fit, which is what "Share
  with Group" was mostly being reached for in the first place. Use **Fit
  this group…**'s batch fit when you actually want one model fit across the
  group.

## [0.10.0] - 2026-07-10

### Added

- **Suggest next angle: Bayesian experimental design for a Knight-shift angle
  scan.** Once the Knight shift analysis window's joint K(θ) fit has
  converged, its new **Suggest next angle** section plans the next scan
  angle from three modes: **Refine parameters** (an information-gain sum
  over every fitted curve — c-optimal on one curve's parameter, or
  D-optimal over all of them, with the same precision-goal/events-factor
  conversion as trending's Suggest next point), **Test misalignment** (fits
  the first-harmonic `AngularFourier2` alternative automatically and ranks
  angles by how well they would tell it apart from the current model,
  reporting the Akaike-weighted preference), and **Resolve assignment**
  (ranks angles by how well they would separate the joint fit's winning
  branch labelling from a near-degenerate runner-up, for a crossing the
  classification-EM step could have assigned either way). Candidate spans
  where two curves' predictions risk misassignment are shaded on the
  utility overlay. Documented in *Reference ▸ Parameter trending ▸ Suggest
  next angle*.

- **`AngularFourier2`, a third K(θ) basis model for testing rotation-axis
  misalignment.** `K(θ) = K_avg + K_1·cos(θ − θ1) + K_amp·cos(2(θ − θ2))`: a
  perfectly aligned rotation axis gives a pure second harmonic
  (`AngularCos2`/`KnightAnisotropy`); a tilted axis leaks a first harmonic,
  so a fitted `K_1` significantly different from zero is fit-level evidence
  of misalignment. Available in the Knight shift window's **Model fit**
  selector; needs at least five shared angles per curve.

### Changed

- **The joint K(θ) fit now records each curve's fit covariance**, serialised
  with the project alongside its parameters — previously
  `KnightJointCurve` kept only value/error triples, silently discarding the
  covariance `ParameterModelFitResult` already carried. This is the
  prerequisite for Suggest next angle; a joint fit saved before this change
  has no stored covariance and needs one re-run to gain it.

- **Canonicalising a fitted θ0 (or, for `AngularFourier2`, θ1/θ2) into its
  small-offset representation now folds the fit covariance exactly**
  (Σ' = J Σ Jᵀ) instead of approximating the marginal uncertainties in
  quadrature. The quoted K_iso/K_ax (or K_avg/K_amp/K_1) uncertainties on a
  folded curve are now exact rather than a conservative approximation that
  ignored their correlation.

- **The Fit Parameters panel's "Knight shift window…" button now hides
  unless the fitted model actually has a Knight-convertible component**,
  rather than showing whenever any series is fitted. **Analysis → Knight
  shift analysis…** remains the unconditional entry point regardless of the
  active series' model.

## [0.9.2] - 2026-07-10

### Documentation

- **Documentation screenshot overhaul.** Repaired the captures that showed
  unreadable or misleading state: the EuO oscillatory fit is framed on
  resolved oscillations instead of a solid block, the grouped YBCO count fit
  uses the damped-precession model its data calls for (χ²ᵣ ≈ 1.0, was 64),
  the PbF₂ F–μ–F figure gains a physical relaxation envelope and a converged
  fit, the logbook view actually shows the metadata columns, and the
  FFT/MaxEnt views present their transform settings instead of a contradictory
  fit verdict. Replaced the matplotlib-rendered parameter-trend, apodisation,
  and Knight-shift figures with real GUI captures (the trend panel now
  demonstrates its own model fits). Added first screenshots for eight
  previously image-less pages: quickstart, loading data (run-info
  provenance), simulation dialog, exclusions, count-domain fitting, spectral
  moments, MINOS asymmetric errors, and photoMuSR period mapping. Corrected
  the FFT apodisation default documented in the Fourier page ("None", not
  "Gaussian").

### Fixed

- **Count-domain fits (Multi-Group Fit window, "F + B (free α)" and "Single
  group" targets) can now recover a realistic signal amplitude.** The grouped
  parameter parser pins every model amplitude absent from the visible table to
  `(1, 1)` — correct for the normalised asymmetry fit, where a per-group
  `amplitude` nuisance carries the real value, but count fits have no such
  nuisance and must recover the amplitude directly. The pinned bound was
  leaking into the count-fit seed, clamping the model to a ~1% modulation
  regardless of the true signal and producing a spuriously large reduced
  chi-square for any realistic asymmetry. The count-fit seed now widens that
  bound before freeing the amplitude.

## [0.9.1] - 2026-07-09

### Fixed

- **Switching FB Asymmetry → FFT with the Batch tab active no longer leaves a
  time-domain model in the Single fit tab.** Leaving the Single tab snapshots
  its form so a hand-built model survives a Single↔Batch round trip, but the
  snapshot's binding identity did not include the fitting domain — after a
  domain switch it replayed the time-domain form (e.g. Exponential + Constant)
  over the frequency default on the next visit to Single. The snapshot now
  only restores into the domain it was taken in (and still restores after a
  round trip back). The corrupt-model restore fallback likewise now picks the
  domain-appropriate default instead of always the time-domain one.

- **Fixed the intermittent background-task deadlock that could wedge a whole
  test shard (and, in principle, freeze the running app).** ``TaskRunner``
  destroyed its worker on the worker thread (a queued ``deleteLater`` posted to
  that thread's event loop). Destroying a Python-subclassed ``QObject`` there
  runs shiboken's ``disconnectNotify`` override under the GIL while ``~QObject``
  holds Qt's signal-connection mutex; if the GUI thread simultaneously builds a
  connection under the GIL (e.g. ``QLabel.setText`` lazily constructing a
  ``QWidgetTextControl``) and wants the same pooled mutex, the two deadlock
  (GIL ↔ connection-mutex ABBA). The worker now moves its thread affinity back
  to the GUI thread before ``run`` returns and is deleted there, so ``~QObject``
  always runs on the GUI thread. See
  [GUI lifetime guidance](docs/GUI_GUIDELINES.md).

- **Opening the Fit Wizard no longer stalls on long runs.** The wizard's
  fingerprint plot (and the result card's data overlay) drew a matplotlib
  errorbar over every point of the raw curve on the GUI thread; both now
  decimate to a fixed point budget for display, via the same shared helper
  the grouping preview uses. Stored data and fit/residual curves are
  untouched — only the drawn preview points are strided.

- **Switching FB Asymmetry ↔ FFT no longer stalls the GUI for seconds when a
  multi-peak frequency fit is set up.** Two causes, both fixed: the
  domain-switch restore path re-derived frequency peak seeds that were
  immediately overwritten by the restored values (and against the previous
  domain's dataset — the stale-seed bug), and the seeding peak detection hit a
  scipy ``find_peaks`` worst case that scans O(n²) on spectra with a drifting
  background. Restore paths no longer reseed (carry-forward still reseeds
  against the current spectrum), and the prominence search window is bounded
  (identical peak selection, pinned by golden tests; ~8× faster in the worst
  case measured).

- **Opening the Global Fit Wizard no longer freezes the application (and, on
  low-memory machines, the whole system).** The wizard's candidate-portfolio
  peak analysis estimated each spectrum's noise floor with a running median
  built from an n×window sliding matrix — for zero-padded spectra that
  materialised gigabytes per call on the GUI thread. The running median now
  uses ``scipy.ndimage.median_filter`` (identical output, ~1000× faster,
  constant memory).

- **Fixed the intermittent crash when toggling FB Asymmetry ↔ FFT (and the
  matching Windows "no screens available" fatal exit).** The cause was a
  PySide/shiboken object-lifetime bug, caught live under guard malloc: the
  ``QWidget.screen()`` / ``QWindow.screen()`` bindings tie the process-wide
  ``QScreen`` wrapper to the calling widget's wrapper, so when a transient
  dialog (fit wizards, model dialog) was garbage-collected, Python deleted the
  live C++ ``QScreen`` while it was still in Qt's screen list — every later
  DPI lookup then walked freed memory. Asymmetry now resolves screens through
  a safe helper (``screen_for``), pins the screen wrappers so the GC can never
  reclaim them, and logs loudly if a screen is ever destroyed mid-session.
  Screen-wrapper ownership: [GUI guidelines](docs/GUI_GUIDELINES.md).

## [0.9.0] - 2026-07-08

### Added

- **Frequency-domain fits now show a draggable fit-range span.** The Fit
  dock's frequency range (``≤ ν ≤``, MHz) is drawn on the spectrum as the same
  shaded band with dashed edges used in the time domain, and either edge can be
  dragged directly on the plot (or typed into the range fields). The span
  follows the displayed axis when it is shown in gauss or relative to a
  reference field, while the range stays stored in absolute MHz.

### Fixed

- **The grouping window's asymmetry preview no longer freezes the GUI on
  large runs.** The live forward/backward preview curve was drawn on the GUI
  thread as a Matplotlib errorbar over every reduced point — cheap for a
  typical run but ~12 s for a long, high-resolution one (≈1 M points), since
  rendering cannot leave the GUI thread. The curve is now uniformly decimated
  to at most 2000 points on the preview worker thread before it is drawn (the
  pane is only a few hundred pixels wide, so the sampling is visually
  indistinguishable), cutting the draw from seconds to tens of milliseconds.
- **The grouping window no longer scans every detector twice when auto-detect
  t0 is on.** With an ``auto_detect`` t0 policy, opening the window or switching
  profile/run ran the full per-detector t0 search once to resolve the grouping
  and again to fill the read-only t0 display — a redundant GUI-thread scan worth
  hundreds of milliseconds on a large, high-detector-count run. The display now
  reuses the consensus the resolve already computed. This also fixes a latent
  mismatch: the display scan merged the reference-dataset metadata that the
  resolve did not, so it could show a t0 that disagreed with the one the
  reduction actually used. The remaining one-off scans (an explicit switch to
  auto-detect, the manual **Find t0** button) now show a wait cursor.
- **A Gaussian/Lorentzian preview on a Fourier spectrum now shows the peak,
  not just the background.** The peak centre ``nu0`` (and height/width) are
  re-derived from the displayed spectrum whenever the run changes, so they no
  longer inherit a stale seed left over from the previous (time-domain or
  other-run) selection — which placed the line far off the MHz axis and left
  **Preview** showing only the flat background. A genuinely restored fit keeps
  its recorded parameters. Multi-peak spectral models are now seeded too: each
  ``GaussianPeak``/``LorentzianPeak`` component is placed on a distinct line
  (strongest first), a weak declared line is seeded rather than gated out, and
  surplus components are spread across the fit window instead of defaulting
  off-screen.

## [0.8.0] - 2026-07-07

### Added

- **The Fourier panel can suggest a matched apodisation filter from the
  data.** The Apodisation section's new **Suggest from data** button measures
  the dominant line of the (unapodised) spectrum inside the field-narrowed
  search window and fills the matched filter — mode and τ, shown in the green
  auto-filled colour — without applying anything: the out-of-date banner
  flags the spectrum and an explicit **Compute FFT** applies the filter. A
  matched filter maximises the line's peak S/N at the cost of ≈2× its
  apparent width, so it is never auto-applied; when no line clears the noise
  baseline (or the dominant line is resolution-limited) the panel says *"No
  clear line to match — leave apodisation off."* Because filtered widths are
  a systematic, the spectral-moments readout now shows a caveat whenever the
  active spectrum was computed with apodisation on (each FFT records its
  window and τ in the spectrum metadata).

- **The Fourier panel now flags a displayed FFT that is out of sync with the
  current settings.** Editing any FFT parameter (display mode, apodisation,
  zero-pad, groups, phases, conditioning, exclusions), or changing the
  time-domain fit range the transform inherits, raises an amber banner above
  **Compute FFT** — "Spectrum out of date — …. Compute FFT to refresh." —
  naming what changed. The spectrum itself is kept on screen (nothing
  disappears under you); the banner clears on the next compute. Parameters
  that are inert in the active mode (e.g. a filter τ while apodisation is
  *None*) never flag.

- **Suggest next point: Bayesian experimental design from a trend fit.** Once
  a trend model is fitted, the model-fit dialog's new **Suggest next point**
  section recommends where to measure next — and how many events to count —
  to constrain the model the most, computed from the fit's own covariance
  (Laplace expected information gain). Choose a single target parameter
  (c-optimal, e.g. "pin down `Tc`") or **All parameters (D-optimal)**; the
  full utility curve is drawn on the trend preview so the *why* behind the
  suggestion stays visible, extrapolated candidates are drawn distinctly, and
  the recommended event count is Monte-Carlo calibrated (the raw rank-one
  estimate is optimistic near critical points). When alternative trend models
  are fitted, an **AIC evidence** line ranks them by Akaike weight and a
  second overlay marks the **best discriminating point** — where the
  competing models' predictions diverge most relative to measurement noise —
  or reports that no discriminating point exists in range. Optional
  **Weight by measurement cost** re-weights the utility by a move-time model
  from the instrument's current position, changing where the marker sits but
  never the underlying physics. Documented in *Reference ▸ Suggest next
  point*. (The core suggestion engine and the first dialog section shipped
  quietly in 0.7.0; this completes the feature and documents it.)

- **Internal: lightweight perf-timing helper for the core layer**
  (`asymmetry.core.utils.perf`). `perf_timer` is a GUI-free context manager
  wrapping seven hot functions (PSI/ROOT loading, grouped-asymmetry
  reduction, effective-grouping resolution, grouped time-domain dataset
  building, aligned grouping, and deadtime preparation) that logs a `PERF
  {event}: {elapsed_ms:.1f} ms ...` record on the `asymmetry.perf` logger
  when enabled, with near-zero overhead while disabled. It shares the
  existing `ASYMMETRY_PERF_LOGGING` env var / "Enable performance logging"
  toggle with the GUI's own PERF lines, so one switch now covers both.

- **Internal: the GUI responsiveness rules are now codified.**
  `docs/GUI_GUIDELINES.md` gains a "Keeping the GUI responsive" section
  distilling the 2026-07 responsiveness programme into copyable patterns —
  the per-event-slot rule, debounced single-flight workers, content-keyed
  caching, signal-blocked table repopulation, hidden-panel paint deferral,
  the chunked progress runner, worker + nested-event-loop call sites,
  teardown rules, and the quiet-machine measurement/stress protocols — each
  pointing at its canonical implementation. `AGENTS.md` carries the short
  form, and the structural harness now bans `QApplication.processEvents(`
  in `gui/` outside the app-startup allowlist.

### Changed

- **Grouping detectors uses less memory and time.** ``apply_grouping_aligned``
  (the per-detector t0-aligned sum behind every grouped reduction) built a
  full-length padded copy of every detector in the group before summing them;
  it now accumulates each detector's aligned slice straight into one buffer.
  The result is bit-identical, but on a 128-detector, 1-million-bin run the
  aligned sum is ~3× faster and the full grouped reduction's peak memory drops
  by ~0.75 GB — the transient copies the largest ROOT/HIFI datasets used to
  allocate on every reduction are gone.

- **Dataset switching in the Groups / Raw-counts and bunched views now reuses
  cached reductions.** Toggling between two runs or two views — or nudging the
  display bunch factor back and forth — no longer re-runs the grouped-count
  build and the counts-first re-reduction from scratch each time; results are
  memoised per run and grouping recipe, so a return to a view already shown is
  served from the cache. A grouping edit (or a co-add / combine that swaps in a
  new run) transparently recomputes; nothing about the displayed numbers
  changes.

- **Frequency-domain spectra draw as lines with an error band, and the
  statistics behind zero padding are now handled for you.** FFT and MaxEnt
  spectra render as solid lines (the convention of every reference muSR
  package) instead of the time-domain errorbar-dots idiom, with a shaded ±1σ
  band when the spectrum carries per-point errors, and a subtle dashed
  marker at the expected Larmor position γ_μ·B when the run's field is
  known (single-run view; absent on the correlation axis and in GLE/PDF
  exports, which draw from the data, not the screen). Because zero-padded
  samples are sinc-interpolated and correlated, frequency-domain fits and
  spectral-moment uncertainties now apply the effective-sample-size
  correction automatically — degrees of freedom count the independent
  samples, χ² is scaled to match, and uncertainties grow by √pad; fit
  results state the applied correction in their advisory row. (WiMDA applies
  the dof part of this correction; Asymmetry additionally corrects χ² and
  the uncertainties for consistency.) The time-domain plot is unchanged.

- **PSI HAL-9500 data now loads directly into the Per-octant grouping.**
  High-field (TF) work on HAL-9500 — the AFM-transition corpus and similar —
  is done per-octant in practice: each azimuthal wedge combines its forward
  and backward detector for better statistics than a lone opposed pair. A
  freshly loaded full HAL-9500 run is therefore grouped per-octant
  immediately, so the angle-resolved per-group analysis is available without
  opening the Grouping window (the previous default was the plain
  Longitudinal forward/backward split, which had to be changed by hand). The
  Detector Layout / Grouping dialogs still pre-select Per-octant for a fresh
  HAL layout, and the transverse-field grouping nudge recommends Per-octant
  instead of steering a TF run to the older ``Transverse (opposed pairs)``
  preset. A run shipping only the forward ring (``MV, F1…F8``) still opens
  Per-octant, each octant degrading to its present forward wedge (the F1-vs-F5
  opposed-pair asymmetry) — exactly what applying Per-octant by hand produces.

- **The first FFT view is framed to where the physics is, with interpolated
  line shapes.** A narrow high-frequency line (a 6 T Larmor line, ~13 G wide
  at 813 MHz) is framed *around* — centred, a few dozen linewidths wide —
  because a from-zero axis renders it sub-pixel. Otherwise the initial window
  frames the highest detected line *or* the expected Larmor region γ_μ·B,
  whichever is wider — so a weak or low-field line the peak detection cannot
  see still gets a sensible window instead of the full Nyquist span, while
  second lines (AFM satellites, muonium/radical lines) are never framed out.
  Line detection measures prominence against a local (block-median) baseline,
  so the coloured noise pedestal of a finely-binned TDC spectrum cannot
  masquerade as signal. A multi-run overlay frames to its highest member
  field. (WiMDA frames its FFT plot around the reference field the same
  way.) The default zero-pad factor is now **4** (previously 1) and the
  factor now goes up to 64 (previously 16): padding is pure sinc
  interpolation — display-smoothness only — but note that padded points are
  strongly correlated, so heavily over-padded spectra fed to frequency-domain
  fits or moment error estimates yield artificially small uncertainties;
  that is why the default stays modest. Saved projects and recipes keep the
  padding they were saved with. All are first-paint seeds: manual zoom and
  settings always win. An auto-computed spectrum now also reports "Computed
  FFT for run *N*." in the status line instead of leaving a stale
  "No FFT computed" message under a freshly rendered spectrum.

- **The FFT tab now computes on view instead of waiting for a click.**
  Opening the **Frequency Domain** tab — or switching runs while on it — for a
  run that has never been transformed synthesises a recipe from the current
  Fourier panel settings and the run's own grouping and computes the spectrum
  automatically, off-thread behind a busy overlay ("Computing FFT for run
  *N*…"). **Compute FFT** remains the explicit way to re-run the
  transform after changing a setting. A multi-run overlay auto-computes its
  missing members too, in waves of 25 ("Computing FFT for *N* run(s)…"),
  re-rendering after each wave until every selected run is included; runs that
  cannot compute (no detector groups, a failed transform) are still skipped
  and reported. Applying a new grouping — or a t0 / deadtime / background
  change through the grouping dialog — now discards the affected runs' FFT
  spectra and recipes and recomputes the active view immediately if it is on
  the frequency domain, so the spectrum "follows the data" the way the
  time-domain plot already does; it no longer just raises the stale banner for
  a regroup (the banner still covers FFT-parameter and time-window edits,
  where recompute stays explicit). The empty-state prompt changed to match:
  "No FFT spectrum for this run. Spectra compute automatically when the run
  has detector groups — check the grouping and the log, or click Compute FFT
  to retry." — and now appears only when auto-compute cannot run. MaxEnt is
  unchanged (explicit cycles only), and opening a project still recomputes
  restored recipes lazily without creating new ones.

### Fixed

- **Custom-column relinking no longer silently breaks once a co-added or
  subtracted run exists.** `DataBrowserPanel.custom_values_by_run()` iterated
  both the run table and the combined-run index as if each mapped run numbers
  to dataset objects, but the combined-run index maps a combined run number
  to its *list* of source run numbers. With any co-add/subtract present this
  raised `AttributeError: 'list' object has no attribute 'metadata'` from a
  Qt slot, silently swallowed by the event loop, so a custom column added or
  edited after a batch fit stopped re-linking into existing trend results.
  The accessor now reads the run table alone — the combined dataset's own
  object already lives there under its combined run number.

- **Dragging a spectral-moments handle at its default window no longer grabs
  an invisible fit-range handle underneath it.** The moments widget's default
  window spans the whole spectrum, which coincides with the frequency panel's
  fit-range state (also seeded to the full extent) — but that fit-range
  selector is never drawn on the frequency panel and has no draggable
  behaviour there (the actual frequency-domain fit reads its range from the
  Fit panel's spinboxes instead), so it was a purely invisible target that
  still won hit-testing priority over the visible moments handle sitting at
  the same position. Hit-testing now excludes fit-range handles on the
  frequency panel entirely; dragging a moments handle at the default window
  works on the first click. Fit-range dragging on the time-domain panel is
  unaffected.

- **Alpha calibration and background-configure grouping scans now run off the
  GUI thread without risking a teardown crash.** Pressing **Estimate** in the
  Alpha Calibration dialog, and opening **Configure…** for a reference-run
  background, group the full forward/backward histograms — a per-detector scan
  that briefly froze the window on large runs. Both now run on a background
  worker, with the button disabled and a busy hint for the duration. The
  worker machinery gained a safety net that makes this robust even when a
  parented child dialog (like Alpha Calibration) is torn down through its
  parent's destruction rather than a normal close: a still-running worker
  thread is handed to the process-level keep-alive instead of being destroyed
  mid-run, which would otherwise abort the process. (An earlier take on this
  change shipped exactly that intermittent crash; it is now covered by
  parent-destruction regression tests.)

- **A typed frequency-domain fit range now actually applies.** The Fourier
  Fit tab's fit-range spinboxes committed a value on the frequency plot panel
  through the same code path as the time-domain plot, but that path
  unconditionally no-opped for frequency panels (they draw no draggable
  fit-range selector, so the guard blocked storing state too, not just the
  artists). A typed range therefore never reached the frequency fit — the
  spinboxes showed the new numbers, but the next render silently mirrored the
  untouched full-spectrum default back into the display, and any fit run in
  between used the full spectrum regardless of what was shown. The frequency
  panel now stores the committed range like the time panel does; the
  no-draggable-selector contract is preserved by gating the mouse hit-test
  itself, which also closes a latent ghost-hit-test path where a click near
  an invisible handle position could otherwise start a "drag" with no visual
  feedback.

- **Four small GUI-responsiveness cleanups from the audit's minor findings.**
  Fit-parameter and global-fit trend/compare plots now coalesce their final
  paint with `draw_idle()` instead of a synchronous `draw()` once a background
  compute or checkbox toggle has already finished rendering. The log panel
  caps at 5000 lines (`QTextDocument.setMaximumBlockCount`) instead of growing
  without bound over a long session. Run Info opens instantly and fills its
  Counts (MEv) / Counts per Detector rows with "computing…" first, backfilling
  the real full-histogram sum a moment later instead of blocking dialog-open
  on a GB-scale array sum. And Load Run Range's folder scan now caps at 20,000
  directory entries — a warning appears in the dialog when a facility folder
  (often a network mount) has more files than that, so the range may need
  manual adjustment instead of the scan hanging indefinitely.

- **Opening a project keeps the window responsive and can be cancelled.** The
  per-dataset restore loop — re-applying each run's grouping and recomputing
  its asymmetry, then recreating combined datasets — ran to completion on the
  GUI thread with no feedback, freezing the window for the whole project
  (50–200 runs in a typical scan). The loop now runs one dataset per
  event-loop turn behind a cancellable progress dialog ("Restoring project"),
  so the window repaints throughout; cancelling stops cleanly at a dataset
  boundary, keeps everything already restored, flags the session as partially
  loaded (so a save hard-confirms first, exactly like a cancelled file
  prefetch), and still restores the browser and plot state for what was
  loaded.

- **The pull-distribution diagnostic no longer freezes the app.** Its up to
  2000 simulate+refit iterations ran synchronously on the GUI thread, kept
  "alive" only by a `QApplication.processEvents()` call inside the progress
  callback — a re-entrancy hazard that also forced the Close button to stay
  disabled for the whole run. Clicking Run now starts the diagnostic on a
  `TaskRunner` worker thread with every input snapshotted first; Cancel stops
  it promptly (`run_pull_distribution` polls a cooperative flag rather than
  raising, so a cancelled run reports its partial result instead of aborting),
  and Close stays enabled throughout — closing mid-run cancels and shuts the
  worker down cleanly instead of freezing or crashing.

- **Generating a synthetic run no longer freezes the app.** The Generate
  Synthetic Run and Generate Multi-Group Run dialogs called
  `simulate_run`/`simulate_count_run`/`simulate_two_period_run`/
  `simulate_multi_group_run` directly on the GUI thread, so a large
  multi-detector template at a high event budget blocked the whole
  application with no feedback and no way to cancel. Generate now runs on a
  worker thread (the dialog snapshots every form input first); the button
  reads "Generating…" and disables for the duration, and closing the dialog
  mid-flight joins the worker instead of crashing. Errors and the delivered
  run are unchanged.

- **Combining runs in the data browser no longer freezes the window.** The
  interactive run-arithmetic actions — Co-add Selected, Subtract Reference
  Run…, and Subtract Selected (signed)… — summed per-detector counts across
  every selected run and re-reduced the result synchronously on the GUI
  thread, blocking the whole application for the duration of the combine.
  The heavy combine+reduce now runs on a background worker while the window
  keeps repainting, with a status-bar message ("Combining runs …") and a busy
  cursor over the table for the duration; the combine entries are disabled
  (and re-triggers ignored) while one is in flight, and closing the window
  mid-combine shuts the worker down cleanly. The programmatic path that
  recreates combined rows when a project opens is deliberately unchanged
  (project restore depends on it completing before it returns), and combined
  results are numerically identical.

- **Switching datasets in the plot panel now rasterises the canvas once, not
  twice.** A content switch reframes the view, and a reframe re-decimates for
  the new window on a deferred refresh one event-loop turn later — but the
  plot path also rasterised synchronously first, so every switch paid two full
  `canvas.draw()` calls and the first was overwritten (with decimation clipped
  to the *previous* viewport) before the user could see it. `_apply_limits`
  now skips its synchronous draw whenever a deferred refresh will genuinely
  run, in both the single-axis and stacked-subplot paths, and falls back to
  the synchronous draw whenever the refresh guard bails (reconstruction view,
  no datasets, a refresh already in progress) so the canvas is never left
  undrawn.

- **Selecting a dataset no longer repaints the hidden frequency panel.** Once
  a run had a cached spectrum, every dataset selection on a time view rebuilt
  and rasterised the invisible frequency plot to keep it warm — a full extra
  synchronous canvas draw per click. The paint now defers until the frequency
  view is actually entered (which always re-syncs from the cache), while the
  sync's bookkeeping — the displayed-run key that drops stale async results,
  and the spectral-moments readout — still updates on every selection.

- **The grouping dialog resolves the effective grouping far less often per
  user action.** Two redundant-resolve defects made `resolve_effective_grouping`
  (which can run a t0 auto-detect scan over every detector's full-resolution
  histogram plus a per-run alpha estimate) fire many more times than the
  action warranted: `_reload_controls_from_seed` re-resolved the draft from
  scratch five separate times to read five different fields of the same
  payload, and `_populate_group_table` rebuilt the group table's four columns
  per row without blocking `itemChanged` — which drives both dirty-tracking
  and the live preview — so every table refresh (dialog open, reseed, preset
  apply, detector-layout accept) fired up to `4 × N_groups` redundant
  resolves. Both now resolve/populate once and pass the result through;
  callers that relied on the implicit `itemChanged` storm now trigger the
  dirty/preview refresh explicitly, exactly once. The live preview's own
  resolve has moved off the GUI thread entirely: the per-keystroke refresh
  slot now only lifts the form payload into a draft profile (cheap widget
  reads) and hands it to the preview pane, whose existing debounced worker
  resolves against the run and reduces in one background pass — so an
  auto-detect t0 policy's full per-detector scan (~0.3 s at 128 detectors ×
  1M bins) can no longer stall typing in the dialog.

- **Switching runs no longer renders the plot one view behind.** The draw
  decimates points for the current view window, but a switched dataset's
  reframe moved the axes only afterwards — so the new run showed only the
  points that fell inside the previous run's window (its own line could be
  missing entirely), and switching back inverted the mismatch. Most visible
  when browsing runs at different fields on the frequency view. The plot now
  re-decimates for the window it just framed.

- **Dragging a spectral-moments window/cutoff handle no longer runs a full
  bootstrap on every mouse-move.** Each drag event used to call
  `spectrum_moments(..., uncertainty="bootstrap", n_bootstrap=256)` on the GUI
  thread — 256 resamples per motion event, textbook drag jank. Mid-drag now
  runs the cheap point-estimate path only (`uncertainty="none"`), and even
  that is coalesced behind a 30 ms single-shot timer (latest-wins, the same
  restart idiom as the grouping dialog's preview debounce, just at drag
  cadence) so a fast mouse-move burst collapses to at most one recompute per
  quiet window. The readout stays live (values track the handle; the "±"
  uncertainty term is simply absent while dragging), and releasing the handle
  fires one full bootstrap recompute so the uncertainties return.

- **HiFi high-TF TDC FFTs are no longer silently truncated to nanoseconds.**
  The FFT window's good-statistics tail cap compared raw per-bin counts to
  the raw peak bin. On finely-binned TDC histograms (24 ps bins with a
  prompt spike at t0 that dwarfs the per-bin decay counts) every bin in the
  run sat below 1 % of the spike, so the cap fired at the first bin after it
  and the transform saw ~40 ns of a 10 µs run — burying spectra under the
  tiny window's sinc ringing and reporting linewidths that were the window's
  resolution, not the sample's (corpus run 687: a 1750 G-wide artefact where
  the true line is 13.5 G). The cap now compares 100 ns block averages, which
  track the decay envelope, dilute the prompt spike, and leave 16 ns
  pulsed-source histograms with their previous behaviour.

- **The Fourier panel's spinboxes no longer clip their digits.** The
  zero-pad factor, Burg pole-scan, and correlation-order spins were capped at
  a text-field width that left the step buttons no room of their own, so the
  inner text area shrank to a sliver (a zero-pad of "16" rendered cut off).
  Spinbox width caps now include a step-button allowance.

- **Grouping Apply accepts groupings that name detectors a run does not
  contain, reducing over the detectors present.** Applying a full-instrument
  preset to a file that exports only some of the instrument's detectors —
  e.g. a HAL-9500 **Per-octant** preset on a forward-ring-only PSI `.mdu` run
  (`MV, F1…F8`, no backward ring) — used to report "Applied grouping to
  0 dataset(s); skipped 1" with no explanation, leaving the run's grouping
  unchangeable even though each octant is still a physically valid group
  (its forward wedge). Apply now filters the forward/backward groups to the
  run's detectors, exactly as the dialog preview and grouping profiles already
  did, and notes the ignored absent detectors in the LOG. A run is skipped
  only when a forward/backward group has *none* of its detectors present
  (e.g. **Longitudinal**, whose analysis group is the entire missing backward
  ring) — and the report now names the missing detectors and the run's
  detector count in the LOG and status bar instead of failing silently.

- **Three spinboxes no longer clip their digits at wide values.** The main
  toolbar's bunch-factor spin, the grouping dialog's bunching-factor spin, and
  the grouped count-fit's exclude-window spins were each capped with a
  hardcoded pixel maximum sized for the text alone; under the real app
  stylesheet the spin-button chrome ate into that budget and clipped values
  near the top of each range (e.g. a 4-digit view-bunch factor). Each now
  sizes its cap from the widest value the range allows via
  `metrics.spin_width_for`, the same fix already applied to the Fourier
  panel's spins.

## [0.7.0] - 2026-07-06

### Changed

- **GLE exports no longer block the interface.** The GLE compile step of every
  figure export (main plot, Fit Parameters, Global Parameter Fit window) now
  runs in the background; a wedged GLE process is stopped after a bounded
  timeout instead of hanging the export. All three export surfaces now share
  one orchestrated sequence with a consistent, scrollable "Export Successful"
  results dialog, and re-exporting to an existing `.gleplot` folder cleans up
  stale `.dat`/`.fit` sidecars left by a previous, larger export.
- **Setup ▸ GLE Setup… validates the chosen executable.** On accept the dialog
  runs the path once and refuses to save one that cannot run or is not GLE,
  showing the reason inline — previously a bad path was saved silently and
  only surfaced later as an opaque export error. Export failures from an
  unrunnable configured binary now name the path and point back to the setup
  dialog.

### Added

- **GLE figure editor.** Exporting a figure to GLE (main plot, Fit Parameters,
  or the Global Parameter Fit window) now opens the exported `.gle` script in
  the gleplot figure editor — an in-app window styled like the rest of
  Asymmetry — instead of the static preview dialog, so scripts can be tweaked
  and re-rendered without leaving the app. The editor also opens when no GLE
  binary is installed (editing still works; its preview reports "GLE: not
  found"), uses the binary configured under **Setup ▸ GLE Setup…**, and is
  reachable any time via **Analysis ▸ GLE Figure Editor…**. Requires
  gleplot ≥ 1.6; older installs keep the static preview dialog.

## [0.6.0] - 2026-07-06

### Added

- **One-command releases.** A new **Cut release** workflow (see `RELEASING.md`)
  bumps `pyproject.toml`, rolls this changelog, commits `release: X.Y.Z` to
  `main`, and pushes the tag that triggers the existing installer builds and
  docs deploy — replacing the manual release-PR-then-tag ritual. The release
  build now fails fast if the tag does not match `pyproject.toml` or the
  changelog was not rolled.
- **Instrument switcher in the Grouping window.** When a project holds runs from
  more than one instrument, the Grouping window now shows an **Instrument**
  selector ("GPS — 3 runs") that swaps the whole editor — its draft, selected
  run, scope panel, and preset list — between them, after the usual discard
  prompt for unsaved edits. It is hidden when only one instrument is loaded.
- **Unified selection-driven grouping editor.** The Grouping window's scope panel
  is now the single **selector**: the run you select there is previewed and
  edited, and the editing target follows that run's status. Selecting an
  inheriting run edits the profile; selecting an overridden (released) run edits
  that run's own grouping — which is now editable, where a released run could
  previously only be created or dropped. A persistent strip above the form states
  what your edits apply to (accent-tinted "Editing profile '<name>' — applies to
  N runs" versus warning-tinted "Editing override for run *N* — this run only"),
  matched by the selected row's tint in the scope list and an "override \*" marker
  on runs with pending edits. There is no separate mode and nothing is disabled;
  switching selection never prompts, so edits to the profile and to several
  overrides **accumulate** in one session. **Apply** commits everything at once —
  the profile to its inheriting runs and every edited override to its own run —
  with the button naming the blast radius ("Apply (profile + 2 overrides)") and
  the status bar naming both parts. The only guard is closing the window with
  uncommitted changes, which lists exactly what would be lost ("profile 'Default
  (GPS)' and overrides for runs 12, 15").

- **Time-zero (t0) policy on grouping profiles.** The **t0 Bin** row gains a
  mode selector — *From file*, *Manual*, or *Auto-detect* — carried by the
  grouping profile as a `T0Policy` (mirroring the α and deadtime policies and
  WiMDA's *FileValues* checkbox). *From file* (the new default) uses each run's
  own file-derived t0 exactly as before, with the spinbox read-only and
  following the preview run. *Manual* is the historical editable override, and
  *Auto-detect* runs the prompt-peak / pulse-edge search on every run at
  reduction time. Critically, a manual or detected t0 edit is now
  **non-destructive**: instead of permanently rewriting each histogram's
  `t0_bin`, the shift is published as an `effective_detector_t0_bins` override
  that the reduction chokepoints align on, so the loaded histograms are left as
  read from the file and an override can be changed or cleared freely. The
  existing **Find t0** button becomes the one-shot fill for Manual mode.
  Existing projects migrate per profile: a stored common t0 that differs from
  the run's file t0 becomes `manual`, otherwise `from_file` (no schema bump).

- **Project-level detector-grouping profiles.** The Grouping window is now a
  *profile editor* rather than a bulk broadcast tool. One named grouping profile
  per instrument fingerprint (instrument + histogram count) captures the
  shareable analysis choices — the forward/backward groups and detector
  assignments, the α balance policy, and the deadtime, background, binning and
  period settings — while each run keeps its own file-derived facts (t0, good-bin
  window, per-detector deadtime). Runs *inherit* their fingerprint's active
  profile automatically: newly loaded runs pick it up, and an α or good-bin edit
  no longer has to be broadcast run-by-run. A run can be explicitly *released
  from* its profile (keeping a per-run grouping override, marked with a "custom
  grouping" badge in the data browser) and later *reattached*. The window adds a
  profile selector (New / Duplicate / Rename), a non-destructive **preview run**
  selector that shows a run's per-run facts without disturbing the draft, an
  instrument **preset** dropdown with a live "Preset: … / Custom (edited from …)"
  chip, a debounced **live asymmetry preview** (computed off the GUI thread, so
  editing stays responsive), and an unsaved-changes guard. Profiles are saved in
  the project (schema v12) and re-resolved onto their runs on open; existing
  projects migrate automatically. Applying a profile reports how many runs it
  reached and how many overridden runs were left untouched.
- **Dedicated alpha, deadtime, and background calibration dialogs.** The three
  corrections that used to live as inline controls in the Grouping window are
  now their own dialogs, opened from a compact status row ("α = 1.2345(67) ·
  diamagnetic · run 2923", "Deadtime: manual …", "Background: …") with a
  **Calibrate…**/**Configure…** button. The alpha dialog highlights and
  auto-selects a likely weak-transverse-field calibration run in its run
  dropdown (from the run's field-geometry metadata and, when recorded, its
  field magnitude), offers **diamagnetic** / **general** / **ratio**
  estimation methods, and shows a live before/after (α = 1 vs. the fitted
  value) preview; accepting a calibration records its provenance, and a manual
  edit of α drops the provenance back to plain "manual". Each vector or
  multi-projection axis (EMU P_x/P_y/P_z, GPS WEP FB/UD, MuSR/HiFi transverse
  pairs) calibrates and stores its own alpha independently. The deadtime
  dialog adds a "maximum correction at t=0" summary; the background dialog
  adds a shaded-window preview for the range/reference-run modes.
- **Detector schematic: multi-group membership and hover detail.** A detector
  that belongs to more than one group (the ordinary case for transverse and
  vector-polarisation layouts, and now visible for HiFi's manual
  transverse-quadrant grouping) is drawn as one thin slice per membership
  instead of showing only its primary group. Hovering a detector shows its id,
  physical label, full list of group memberships, and exclusion state; each
  group button shows a live member count, and a **Clear excluded** button
  resets every exclusion in one action. A source-audited pass confirmed the
  EMU `Vector Polarization` preset's octant composition is internally
  consistent with the layout's own detector angles (and remains an Asymmetry
  construct with no facility-documented equivalent) and that the HiFi and MuSR
  schematic orientations already matched their respective user manuals.

### Changed

- **"Instrument" replaces "fingerprint" throughout the Grouping window and its
  documentation.** The user-facing term for a run's `(instrument, histogram
  count)` identity is now plainly "Instrument"; the scope panel is headed "Runs
  of this instrument", and the detector count is shown ("GPS (6 detectors)") only
  when two variants of the same instrument are both loaded. The internal
  `ProfileFingerprint` API is unchanged.

- **macOS release binaries are Apple Silicon (arm64) only.** GitHub Releases
  publish a Windows x64 installer and a single macOS arm64 DMG; the Intel macOS
  build was dropped because PyPI ships no Intel macOS `pyhdf` wheel. Intel Mac
  and Linux users install from source.

### Removed

- **`.grp` file Load/Save.** The Grouping window's "Load .grp" / "Save .grp"
  buttons, and the underlying line-based `.grp` serialization
  (`GroupingDialog.serialize_grp`/`parse_grp`), have been retired. Project
  persistence (grouping profiles saved in `.asymp` files) and instrument
  presets now cover what `.grp` files were for — sharing and reusing a
  grouping/calibration between sessions — without a separate file format to
  keep in sync with the profile schema. Existing `.grp` files are unaffected
  on disk; there is simply no in-app way to read or write them any more.

### Fixed

- **Changelog history repaired.** A re-land merge (#175) had accidentally
  deleted the `## [0.5.0] - 2026-06-21` heading, leaving all of 0.5.0's
  released notes stranded under `[Unreleased]`, and a later entry landed
  inside the released section. The heading is restored (the section again
  matches the release commit exactly) and the misplaced entry moved here.
- **Stale persisted instrument identities now self-heal on reload.** A run whose
  saved grouping named the wrong instrument (e.g. a FLAME run stored as "GPS" by
  an earlier version with broken detection) stayed wrong forever: the stale string
  pinned the wrong profile fingerprint, so the run inherited a mismatched profile
  and kept the wrong preset's group names. A freshly loaded run is now treated as
  the ground truth for its own instrument — when detection positively disagrees
  with the stored value, the detected instrument wins (the run's grouping and
  metadata are corrected and the stale instrument-dependent structure is
  discarded in favour of the loader defaults), so the run re-detected as FLAME no
  longer inherits a (GPS, 8) profile. Inconclusive detection leaves the stored
  value untouched, and a matching value is preserved byte-identical. Saved
  profiles are never modified; only runs heal.
- **PSI analysis convention in the GPS/FLAME/HAL presets.** PSI names detectors
  by beam direction, and for surface muons the initial polarisation points toward
  the *Backward* detector, so the PSI/musrfit analysis convention is
  `A = (B − αF)/(B + αF)` (GPS instrument paper, Amato *et al.* 2017, Eq. 2). The
  loaders already honoured this, but the built-in GPS, FLAME and HAL-9500
  presets declared the beam-Forward group as analysis-forward, so a preset used
  headless (core) reduced with the wrong sign/leg. Every PSI Longitudinal preset
  now declares the Backward-named group in the analysis-forward slot, and the GPS
  `WEP` `FB` projection follows musrfit's `forward=2(B) backward=1(F) alpha=0.75`
  so it reduces to `(B − 0.75F)/(B + 0.75F)`. The GPS spin-rotated combined-pair
  preset was also fixed: the ~50° upward-rotated spin points along the
  **Backward–Up** diagonal (not Forward–Up), so it is now
  `Spin-rotated (B+U/F+D)` (was `F+U/B+D`). The grouping-dialog beam→analysis
  swap is widened to recognise single-letter (`F`/`B`) and compound (`B+U`) group
  names as defence in depth, and no longer double-swaps a fixed preset.

## [0.5.0] - 2026-06-21

### Added

- **Robust batch seeding for near-transition oscillatory scans.** A block-separable
  F-B asymmetry batch (every free parameter Local — e.g. an EuO ZF temperature scan
  approaching `T_C`) now honours the **Chain from previous run** / **Auto** seeding
  mode it previously ignored: runs are fit in physical-scan order, each warm-started
  from the previous good run, and a run that converges onto the spurious branch
  (amplitude collapsed to ~0 or frequency discontinuous with the trend) is detected
  and reseeded once from the good-run trend before being kept. New core engine
  `asymmetry.core.fitting.fit_asymmetry_series` plus shared seeding/diagnostics in
  `asymmetry.core.fitting.series_seeding` (`diagnose_series`,
  `detect_amplitude_collapse`, `detect_frequency_outliers`, `suggest_series_seeds`,
  `recommend_series_seeding`), reused by the grouped-series Auto policy so both batch
  paths agree on when to chain.
- **Batch outlier signpost.** When a finished batch's ν(T)/A(T) trend shows the
  collapse/outlier signature, the Batch tab now surfaces a banner that points at the
  per-run **Initial Values…** warm-start and offers a one-click **Use suggested
  per-run seeds** — filling the per-run table with descending-frequency seeds
  interpolated from the cleanly-fit runs and re-running in Independent-seeds mode
  (automating the proven manual cure).
- **Angle-dependent muon Knight shift** in the parameter-trend panel. Fitted
  oscillation components (local field `field_n` or frequency) convert to the
  muon Knight shift `K = (ν − ν_ref)/ν_ref` against either reference: the
  applied field `ν_ref = γ_µ·B` (no reference line needed, the default) or a
  designated fitted component (covariance-aware). Per-component `K[...]` traces
  carry a chosen display unit (ppm / per-cent / auto). Configured from the
  **Knight shift…** button; see
  `asymmetry.core.fitting.knight_shift` for the scriptable API.
- **First-class Angle (°) trend axis** with a **Fold** control that wraps a
  periodic single-crystal rotation into one period (180° or 360°) for display
  and `K(θ)` fitting; the stored angles are unchanged.
- **`K(θ)` anisotropy basis models** for the Angle axis: `KnightAnisotropy`
  (`K_iso + K_ax·(3cos²θ − 1)/2`, axial dipolar) and `AngularCos2`
  (`K_avg + K_amp·cos2(θ − θ₀)`, two-fold), in degrees.
- **Joint `K(θ)` fit** (**Joint K(θ) fit…**): fits one `K(θ)` curve per
  component simultaneously and, at each angle, assigns that angle's component
  points one-to-one to the curves they best fit (Hungarian matching, iterated
  fit ↔ reassignment). The selected `K[...]` traces are reordered **in place**
  so each follows one physical site continuously through crossings, with the
  per-curve fits overlaid and the resolved crossings banded. Core engine in
  `asymmetry.core.fitting.angular_assignment`.
- **Clogston–Jaccarino `K`–`χ` helper** (`clogston_jaccarino_fit`, API-only):
  fits `K = K_0 + (A_hf/N_A μ_B)·χ` to extract the hyperfine coupling and the
  `χ`-independent offset.
- **Transverse-field grouping nudge** (B8a): a transverse-field run loaded on a
  longitudinal-default instrument (e.g. PSI GPS) now surfaces a non-blocking hint
  to switch off the `Longitudinal` (Forward/Backward) grouping — which washes out
  the precession and collapses the time-domain fit — toward the recommended
  spin-rotated/transverse preset. The Grouping dialog points at the Detector
  Layout editor; the editor pre-selects the recommended preset (e.g. GPS
  `Spin-rotated (F+U/B+D)`) so applying it is one click. The recommendation is a
  pure helper, `asymmetry.core.instrument.recommend_grouping_preset(layout,
  field_direction)`; nothing is auto-applied.
- **PSI field geometry from free text**: the PSI `.bin`/`.mdu`/`.root` loaders
  now derive `metadata["field_direction"]` from an explicit `TF`/`LF`/`ZF`
  (or transverse/longitudinal/zero-field) tag in the run comment/setup/title
  (`asymmetry.core.io.base.field_direction_from_text`). Consistent with the
  field-geometry policy, geometry is taken only from an unambiguous string —
  never inferred from the field magnitude or the sample/detector orientation —
  and is left blank when absent or ambiguous. This lets the grouping nudge fire
  on PSI GPS data, which carries no structured field-state code.

### Fixed

- **Knight-shift / `K(θ)` fits survive save and reload**: model-fit overlays on
  the first-class **Angle** axis previously lost their axis key on load
  (`angle` collapsed to `run`), so the curves silently dropped out of the trend
  plot. The joint fit now also stores its per-curve overlays, reorder
  permutation and crossing markers with the project, so the whole fit is
  reconstructed deterministically on reload regardless of the per-group
  snapshot.
- **Knight-shift K traces are removable**: the **Remove** action now deletes
  selected `K[...]` traces by dropping their component from the conversion (so
  they do not regenerate) and clears any joint fit spanning them; obsolete
  `K⟨n⟩` track columns from earlier builds are migrated away on load.
- **Y-parameter multi-selection no longer collapses**: interactive cell widgets
  in the Y-parameter table no longer steal keyboard focus from the selection
  model, so a Shift+Arrow multi-selection survives mouse interaction.

- **Send to Batch carries the current single-fit seeds**: the **Send Model to
  Batch** action now seeds each batch parameter from the Single tab's current
  table values (which reflect the latest fit once one has run) instead of only
  copying the composite model. Previously the batch Parameter Classification
  fell back to model defaults or stale preserved state — e.g. a leftover
  frequency seed of 1.355 instead of the just-set value (BUG B8c).

## [0.4.0] - 2026-06-14

This release marks the completion of the Wimda parity programme: Asymmetry now
covers the analysis workflows of the reference Wimda tool — including
per-projection alpha estimation, grouped-series fitting, trend propagation, and
the PSI GPS detector layouts — within the scriptable core and PySide6 desktop
application.

### Added

- **Per-projection alpha**: the asymmetry reduction now resolves alpha per
  declared projection rather than only for the canonical EMU axes. The
  vector-alpha table has one editable row per projection (rebuilt when
  projections change), so non-canonical presets (GPS WEP FB/UD, the
  MuSR/HiFi transverse pairs) can be recalibrated and estimate their own
  alpha; values, errors, and reference-run provenance round-trip through
  `.grp` save/load and survive detector-layout edits.
- **PSI GPS detector layout**: built-in GPS detector geometry shipped in both
  BIN and ROOT loader variants.
- **Domain representation model** (`asymmetry.core.representation`): each
  dataset now carries up to four named representations (`time_fb_asymmetry`,
  `time_groups`, `freq_fft`, `freq_maxent`), each holding a recipe (for
  recompute-on-load), a `FitSlot` (most recent fit), and a trend-state dict.
  `FitSlot` tracks provenance (`"none"`, `"single"`, `"batch"`, `"global"`),
  the owning `FitSeries` id, and divergence / include-in-trend flags.
- **FitSeries** (`asymmetry.core.representation.series`): renamed from
  `Batch`; adds `member_kind` (`"runs"` / `"groups"`), `nuisance_params`
  (group-only, always per-(run,group)), and `member_source_run` (maps
  synthetic group keys to physical run numbers). Group member keys follow the
  convention `-(source_run * 1000 + group_index)`.
- **ProjectModel** (`asymmetry.core.representation.project_model`):
  in-memory owner of all representations and series; provides
  `refresh_divergence()` (group-aware), `trend_runs_for_batch()`, and
  `set_member_trend_inclusion()`.
- **TrendState** dataclass (`asymmetry.core.representation.trend_state`):
  formalises the opaque trend-state dict as a typed dataclass with
  `to_dict()`/`from_dict()` and a legacy passthrough for unknown keys.
- **Schema v6 → v7**: additive migration adds `member_kind`, `nuisance_params`,
  `member_source_run` to existing series; normalises `trend_state` to the
  structured shape; group series are now persisted in `batches`.
- **Grouped series fitting** (`fit_grouped_series`): new engine entry point
  that runs individual, batch, or global grouped fits over N runs, recording
  results as a `FitSeries(member_kind="groups")`.
- **Shared result summary** (`asymmetry.core.fitting.result_summary`):
  `fit_result_summary()` produces an identical compact JSON-serialisable shape
  for both run-batch and grouped-series recording.
- **Fit-series-centric UI** (Phase 3): scope is derived from context rather
  than selected. Member kind follows the active representation; member set
  follows the data-browser selection; relationship (single / batch / global)
  follows the parameter-role table.
  - **Multi-Group Fit window** now has separate **Single** and **Batch** tabs
    (both `GlobalFitTab(member_kind="groups")`).
  - **Parameter role table** unified to `Global` / `Local` / `Fixed` for
    physics parameters in grouped fits; nuisance parameters are always Local
    for multi-member fits.
  - **Pipe-back**: after a batch fit, each member's result and role annotation
    are piped back to the **Single** tab. A dedicated **Batch** column in the
    single-fit parameter table shows each parameter's batch role.
  - **Send Model to Batch** action seeds the Batch tab's composite model from
    the Single tab's current state.
  - **Add to Series** action adds a compatible single fit to an existing
    run-membered `FitSeries`.
  - **Initial Values…** dialog: a members × parameters grid for per-member
    seed values (both F-B Asymmetry Batch and grouped Single/Batch tabs).
  - Removed dead scope-selector machinery (`_mode_combo`, `allowed_modes`
    ctor param, `grouped_mode_changed` signal).
  - Relabelled **Global** fit tab to **Batch** throughout (global is now a
    derived relationship, not a separate surface).
- **Representation-aware Fit Parameters panel** (Phase 4):
  - Panel operates on a **pull model**: `_refresh_trend_panel()` reads the
    active representation's `FitSeries` from `ProjectModel` and calls
    `FitParametersPanel.load_representation_series()` after each fit and on
    every representation switch.
  - **"Showing:" label** in the panel header indicates the active
    representation (`F-B Asymmetry`, `Detector Groups`, `FFT`, `MaxEnt`).
  - **Series buttons** (one per `FitSeries` for the active representation)
    replace the old UUID-keyed group buttons.
  - Selecting a series button emits `series_selection_changed`, which
    highlights the member runs in the Data Browser with an amber tint.
  - Grouped fits now appear in the trending panel (previously they did not).
  - FFT batch-fit series resolve field/temperature metadata from
    `_frequency_spectra_by_run` rather than the data browser.
- **Apply Fourier to selection**: copies the active run's FFT recipe to all
  other selected runs and regenerates their spectra, enabling a consistent
  series configuration without manual per-run retuning.
- **Domain navigation redesign**: the toolbar's domain buttons are now grouped
  under **Time domain** and **Frequency domain** cluster headers with a
  reserved **MaxEnt** button. The `active_view_changed` signal now fires on
  every representation switch, driving both fit-dock mode and trend-panel
  refresh.

### Changed

- `GlobalFitTab` constructor parameter `allowed_modes: tuple` replaced by
  `member_kind: str` (`"runs"` or `"groups"`); the member kind is fixed per
  instance and follows the active representation, not a UI selector.
- `CURRENT_SCHEMA_VERSION` bumped from 5 to 7 with additive v5→v6 and
  v6→v7 migrations.
- `Batch` class in `asymmetry.core.representation` renamed to `FitSeries`
  (module renamed from `batch.py` to `series.py`).
- Fit Parameters panel `_group_fit_results` is now keyed by `batch_id`
  (series-keyed) rather than ad-hoc UUID group IDs.
- `DataBrowserPanel.clear()` now also resets `_highlighted_runs` so series
  highlights from a previous project do not bleed into the next project.

## [0.3.4] - 2026-05-20

### Changed
- Vector-polarization plotting now keeps `Auto Y` active in `ALL` mode, recalculates per-polarization Y limits on redraw, and preserves the manual Y-lock for stacked views.
- Vector-polarization `ALL` views now show fit-range indicators correctly across the stacked polarization subplots.
- Returning from grouped or frequency views to F-B asymmetry now restores the vector-polarization selector reliably.

## [0.3.3] - 2026-05-18

### Added
- Added grouped time-domain fitting support with a dedicated multi-group fit window, grouped count-model fitting flow, and initial documentation for the new workflow.

### Changed
- Improved plot responsiveness during navigation and updated grouped plotting so individual-group views retain full traces while fit previews and fitted overlays respect the active fit window.
- Refined grouped fit parameter handling, including default fractionized multi-group models, stronger dependent-fraction enforcement, improved grouped parameter write-back, and clearer additive-term parameter numbering for fractionized sum-of-products.
- Restored grouped fit-window controls and scrolling behavior in the individual-groups view, including clearer fit overlays and grouped plot interaction updates.

### Documentation
- Expanded grouped time-domain fitting and detector-grouping documentation, and recorded the porting study notes for the multi-group time-domain fitting workflow.

### Tests
- Added regression coverage for grouped time-domain fitting, grouped plot behavior, grouped fit-window handling, grouped parameter synchronization, and composite-model numbering semantics.

## [0.3.2] - 2026-05-11

### Changed
- Packaged GUI builds now load the splash logo more reliably from bundled resources and include the spinbox SVG arrow assets required by the Qt stylesheet.
- GLE export compilation now runs from the export bundle directory so generated `.dat` and `.fit` sidecars resolve correctly in packaged builds, and preview handling is more robust after export failures.
- Co-add compatibility now ignores per-run frame-count metadata when grouping settings otherwise match, and combined-run log temperatures now display as event-weighted averages.
- Global-fit parameter role selections are preserved after fit completion, and long fit-function formulas wrap more cleanly in the fit UI.

## [0.2.1] - 2026-04-17

### Changed
- Combined datasets now mirror the grouping state of their hidden source datasets, and grouping edits on a combined row update the hidden sources before rebuilding the combined result.

### Documentation
- Documented the stricter co-add grouping rules, mixed-source restriction, and the way grouping edits on combined datasets propagate back to their source runs.

### Tests
- Added regression coverage for grouping-compatible co-adds, blocked mismatched/mixed-family co-add attempts, and grouping edits applied through combined datasets.

## [0.2.0] - 2026-04-03

### Added
- Parameter-model field component `GaussianLCR` in Eq. (4) notation from PRL 135, 046704 (2025): `lambda_LCR(B) = f * G(B; B0; Bwid)`.

### Changed
- Parameter-model docs now explicitly state that Redfield exponent `m` is dimensionless.
- In the model-fit GUI for field-series parameter fits, component selection now avoids redundant constants: Lambda-like y-parameters show `Lambda_bg` and hide `Constant`, while non-Lambda y-parameters show `Constant` and hide `Lambda_bg`.
- Model parameter fits and cross-group parameter fits now run asynchronously in the GUI, with explicit in-progress status text and temporary control locking to avoid blocking the UI.
- Composite fit models now share a single amplitude parameter across each multiplicative/divisive chain instead of assigning a separate amplitude to every factor.
- Asymmetry uncertainty calculation now follows Mantid `AsymmetryCalc` behavior, including default uncertainty for zero-denominator bins.
- Main plot now suppresses bins with non-positive grouped denominator (`F + alpha*B <= 0`) to avoid displaying undefined asymmetry points.
- Main plot bunch-factor control has been removed; bunching is managed in the Grouping workflow.
- Grouping deadtime correction now uses Mantid-style good-frame normalization: `Ncorr = N / (1 - N*tau/(dt*good_frames))`.
- Grouping dialog bunching-factor input range has been expanded to support large values.
- Main-plot limit controls now use independent `Auto X` / `Auto Y`; manual X/Y limits apply on Enter and no longer require an Apply button.
- `Auto Y` now computes limits from points inside the current X range and prioritizes reliable foreground points.
- Run Info now provides include-in-browser checkboxes and per-row log plotting in both the primary table and Advanced subwindow.
- Advanced Run Info metadata filtering now includes an inline search field, and the summary table exposes sample orientation for promotion into the Data Browser.
- Data Browser extra metadata columns now use friendly labels for known Run Info fields.
- Project persistence now round-trips grouping settings and restored plot limits more reliably, including list-returning/multi-period loader paths.
- Main-plot GLE export has moved from File/toolbar menu actions to in-panel controls: **Export Plot(s) to GLE** with a PDF/EPS format selector.
- Main-plot GLE export now supports data-only or fitted exports for plotted datasets, label-based sidecar filenames, and exports data as error bars plus fits as line curves when present.
- Main-plot `.dat` sidecars now include run/grouping metadata headers and are rewritten after GLE save so metadata survives helper-generated file overwrites.
- Main-plot ``.fit`` sidecar headers now include fit-function descriptions, fit statistics, and fitted parameter values/uncertainties when available.
- Grouping launch now preselects the highlighted runs, and newly loaded runs inherit the most recent in-browser grouping payload from the highest run number when possible.
- Two-period red/green grouping mode now computes `G-R` and `G+R` in asymmetry space (`A_G - A_R`, `A_G + A_R`) with uncertainty propagation by quadrature.
- Multi-run overlays in RG mode now use contrasting colors for additional runs so selected traces remain visually distinguishable.

### Documentation
- Updated the composite-model guide to document shared amplitudes across multiplicative/divisive chains and the resulting formula/parameter-table behavior.
- Updated the GUI user guide to document alpha display, Run Info search/orientation workflows, friendly Data Browser metadata headers, grouping preselection/template inheritance, and persistence details for dynamic columns and grouping settings.
- Documented the main-plot export workflow for plotted datasets, including data-only exports, label-based ``.dat``/``.fit`` naming, metadata-rich ``.dat`` headers, annotation export, and ``.fit`` header metadata.
- Documented two-period RG mode behavior in the GUI guide, including mode definitions, asymmetry-space `G±R` formulas, uncertainty propagation, and plotting color behavior.

### Tests
- Added regression and end-to-end persistence tests for:
	- plot-limit restore with dataset replot,
	- grouping override save/restore,
	- multi-period restore dataset selection,
	- project round-trip restoring grouping and axis limits,
	- Run Info/Data Browser synthetic column integration.
- Added regression tests covering two-period `G-R` asymmetry-space subtraction and multi-run RG overlay color distinction.

## [0.1.0] - 2026-03-09

### Added
- Initial release of Asymmetry μSR data analysis library
- Core data structures: `MuonDataset`, `Run`, `Histogram`
- ISIS muon NeXus file loader with metadata extraction
- Logbook/run-table management for multiple datasets
- Data transformations: asymmetry calculation, grouping, rebinning
- Fitting engine with iminuit backend
- Built-in μSR fit models: exponential, Gaussian, stretched exponential, oscillatory, static GKT
- Global (simultaneous) fitting with shared and local parameters
- Fourier analysis: FFT with apodization windows (Hann, Hamming, Blackman, Bartlett)
- PySide6-based GUI with data browser, plot panel, fit panel, and fit parameters panel
- GLE export integration via gleplot for publication-quality parameter trend plots
- Interactive plot panel with Matplotlib backend
- Data browser with sortable columns and Excel-style filters
- Fit parameters panel with matplotlib and GLE plotting options
- Command-line interface: `asymmetry` and `asymmetry-gui`
- Comprehensive test suite with 97 tests and 71% coverage
- Sphinx documentation with user guide and API reference
- Support for Python 3.10, 3.11, 3.12, and 3.13

### Technical Details
- Pure-Python core library with no GUI dependencies
- Plugin-based architecture for data loaders and fit models
- Separation of concerns: core analysis engine vs. GUI
- Full scriptability for batch processing and Jupyter workflows
