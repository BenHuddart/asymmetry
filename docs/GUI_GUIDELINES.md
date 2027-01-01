# GUI Guidelines

How to build GUI in Asymmetry so it stays consistent, scale-safe, and free of
the drift the panel refresh removed. Rules first; the harness enforces the
load-bearing ones mechanically (`python tools/harness.py structural`).

The one-line rule: **colours from tokens, fonts from builders, sizes from
metrics, and extend a shared widget rather than fork it.**

GUI code lives in `src/asymmetry/gui/` and wraps `asymmetry.core`; it never
reimplements analysis. Keep long work off the GUI thread (see Threading).

## Design tokens and palette

`gui/styles/tokens.py` is the **only** source of colour. Every chrome colour is
a named semantic token (`ACCENT`, `TEXT_MUTED`, `SURFACE`, `WARN`, `ERROR`,
`OK`, `WHITE`, `WARN_BANNER_BG`, …). Reference the token; never write a hex
literal in `gui/` outside `styles/`.

- Add a token when a colour carries **meaning** (a new banner state, a new
  semantic surface) and reuse the closest existing token when the meaning
  already exists. A one-off colour used in a single place is still a token —
  give it a semantic name and a short comment.
- The only sanctioned hex literals are **specialist, non-chrome** colours:
  matplotlib scientific-plot colours, QPainter icon fills, and deliberate accent
  cycles (e.g. the fraction-group palette). These live in an allowlist in
  `tools/harness.py` — see *What the harness enforces*.

## Typography

BENCH point sizes live in `gui/styles/tokens.py`. Use the typography builders
`header_font()`, `section_label_font()`, `status_font()`, and `footer_font()`,
or `mono_font()` from `gui/styles/fonts.py`. Uppercase section headers come
from `make_section_header()`, which `PanelSection` also uses.

## Sizing

Derive pixel sizes from `gui/styles/metrics.py`, which measures the **live**
application font at call time:

- `field_width_for(chars, widget)` — min-width for a line edit / spinbox holding
  N characters (frame padding included). Use `dialog_width(chars)` for dialogs.
- `row_height(font=None)` — table row height (line height + padding).
- `char_width(n, font=None)` — raw N-character width.

**Literal-pixel geometry is banned** for `setFixedWidth`/`setMinimumWidth`/
`setFixedHeight`/`setMinimumHeight`/`setFixedSize` with an int literal **>= 24**:
a fixed width can clip text when the active font metrics change.
Small paddings and hairlines (< 24 px) are fine. A genuine design *floor* on a
canvas/table/scroll-area that metrics cannot derive may be allowlisted in
`tools/harness.py` with a reason — but prefer a metrics helper, and prefer
letting layouts size themselves (e.g. `QComboBox.setMinimumContentsLength(N)` is
font-relative and needs no pixel width).

## Display scaling

Qt scales logical coordinates and point-sized fonts for the current display.
Use the shared typography builders and size content from font metrics. The
application applies the BENCH palette and body font before building the first
project, then applies the stylesheet before showing the window. Widgets that
depend on the styled size can measure it when they are shown.

## Panel anatomy

Build a panel from the shared primitives, not ad-hoc layouts.

**`PanelSection`** is the one titled-section primitive (static or collapsible):

- **Everyday** controls go in static sections (`PanelSection(title)`) that are
  always visible.
- **Advanced** controls go in a collapsible section
  (`PanelSection(title, collapsible=True, expanded=False)`) with **persisted**
  state via `settings_key`. Convention: `"<panel>/sections/<slug>"` (e.g.
  `"alc/sections/calibration"`). A panel-local `_collapsible_group(...)` factory
  that wraps `PanelSection` with this key convention is the sanctioned pattern
  (see `panels/alc_panel.py`).
- Use `set_hint()` for a one-line muted description and `set_title_suffix(html)`
  for a right-aligned collapsed-section summary chip ("3 exclusions").

**`ActionFooter`** is the pinned footer for a panel's primary actions, status,
and progress: `add_primary(verb)` / `add_secondary(...)`, `set_hint(...)`,
`set_status(html)`, `show_progress(...)` (determinate or busy) / `hide_progress`.
`add_compact_row(...)` puts several buttons and chips on one wrapping row.
The primary action is a **verb first** ("Run fit", not "Fit run"). For fit-tab
run controls reuse `FitRunControls` (the shared Stop/Cancel + progress widget).

**`KeyValueGrid`** renders read-only results (`set_rows([(label, value), …])`).

**Chips and result boxes** come from `gui/styles/widgets.py`:
`fit_quality_chip_html(...)`, `info_html`, `warning_html`, `error_html`,
`success_html`, `make_warning_banner`, `make_context_chip`,
`make_confidence_chip`.

Drive **conditional visibility** from core predicates (a core function returns
whether a control applies to the current dataset/mode). Never re-derive a mode
list or capability check in the GUI — that duplicates core logic and drifts.

## Shared widgets inventory

Extend the shared widget; never fork it. (A duplicate implementation fails the
structural harness.)

- **`FloatLimitField` / `AxisLimitControls`** (`widgets/axis_limits.py`) —
  validated numeric limit fields and axis min/max controls.
- **`create_canvas`** (`widgets/mpl_canvas.py`) — the only sanctioned
  `FigureCanvasQTAgg` factory.
- **`FitRunControls`** (`widgets/fit_run_controls.py`) — shared Stop/Cancel
  button + optional progress bar for fit tabs.
- **`PanelSection`** (`widgets/panel_section.py`) — the one titled/collapsible
  section primitive.
- **`ActionFooter`** (`widgets/action_footer.py`) — pinned footer: buttons,
  hint, status chip, progress.
- **`InspectorPage`** (`widgets/inspector_page.py`) — a dock page's scroll area
  above its pinned footer. A page that uses it owns the only vertical scroll area.
- **`FitPageFooter`** (`widgets/fit_page_footer.py`) — the fit tabs' footer: run
  buttons, `FitRunControls` progress and the verdict.
- **`KeyValueGrid`** (`widgets/key_value_grid.py`) — read-only label/value grid.
- **Chip / result-box builders** (`styles/widgets.py`) — `fit_quality_chip_html`,
  `info/warning/error/success_html`, `make_warning_banner`, `make_*_chip`.
- **`make_menu_button`** (`styles/widgets.py`) — compact button that opens a
  menu, such as **+ Column** and **⋯**.
- **`LoadingOverlay`** (`widgets/loading_overlay.py`) — translucent busy overlay
  over one widget while work is in flight.
- **`DockHeader`** (`widgets/dock_header.py`) — BENCH dock title bar
  (`setTitleBarWidget`).
- **`PinnedFirstColumnTable`** (`widgets/pinned_column_table.py`) —
  `QTableWidget` with a synced frozen column-0 overlay view, bidirectional
  vertical scroll and width sync, header click/context-menu signals, and
  left-edge reveal on keyboard navigation and editing. Set `row_painter` to draw
  a row across both views, as `widgets/group_header.py` does for group headers;
  its `header_layout` serves painting and hit-testing alike.
- **Wizard cards / decision trail** — `WizardAnswerCard`, `DecisionTrail`,
  `ModelFamilyPicker` (`widgets/`).
- **Wizard stepper and comparison surfaces** — `WizardStepper` (step
  navigation), `RunProgress` (header, trail, live log and Cancel for a running
  step), `SeriesFitCanvas` (series overlay with A/B fits and residual strips),
  `ScreeningLeaderboard`, `ModelComparePanel` (pick A, pin B, overlay,
  parameter table and trend; both wizards use it, the single-run one with
  N = 1; `set_candidates` lists rows ranked by a criterion, `set_ladders` the
  rungs of sharing ladders), its rows (`CompareRow` is the shell; subclass it
  as `CandidateRow` and `RungRow` do rather than adding a second row widget),
  and `ParameterTraceStrip` (small multiples of local-parameter traces with
  their trend quality) (`widgets/`). Per-run series colours come from
  `series_colours` (`utils/series_colours.py`).
- **`WizardWindowBase`** (`windows/wizard_base.py`) — subclass this for a new
  guided-wizard window; it owns the `TaskRunner`, progress UI, staleness,
  cancel/closeEvent, and styled chrome. Do not hand-roll a wizard skeleton.

Sizing/formatting helpers: `metrics` (above), `compile_gle`
(`utils/export.py`), `format_param_label` (`utils/formatting.py`).

`app_data_dir()` (`utils/app_data.py`) resolves the shared application-data
location without creating it. File-writing workers create their destination
folders; path queries and closing an untouched window do not.

Qt event overrides (`closeEvent`, `eventFilter`) never raise; handle file
`OSError` at the boundary inside them.

Defer a widget callback to the next event-loop turn with
`call_soon(widget, callback)` (`utils/call_soon.py`); destroying the widget cancels
it. `QTimer.singleShot(0, self.method)` still runs after `self` is destroyed.
Before PySide6 6.12, `QTimer.singleShot(delay, widget, callback)` loses an
exception raised in the callback or reports it as an unrelated error, so the crash
log misses it.

## Threading

Never run long work (file I/O, fits, transforms, reconstructions) on the GUI
thread. Use `TaskRunner` in `gui/tasks.py` (or the fit-panel worker pattern)
with a cooperative cancel path, marshal results back as plain objects via queued
signals, hold strong references to live threads, and shut them down in
`closeEvent`. Never construct a bespoke `QThread` in `gui/`, and never connect a
worker signal to a bare lambda/partial that touches widgets — route through a
GUI-thread `QObject` method.

`TaskRunner` keeps every worker QObject on the GUI thread throughout its
lifetime. Its registered `run` slot executes on the background thread through an
explicit direct connection; it accesses only Python task state and emits signals.
Registered relay slots receive progress and terminal signals through explicit
queued connections. Callers may emit progress and poll cancellation, but must not
access widgets or mutate QObject state from the task callable. Never move worker
affinity: concurrent affinity changes and GUI QObject destruction can invert the
GIL/Qt connection-mutex lock order. Thread completion schedules worker deletion on
the GUI event loop, including after bounded shutdown or reaper adoption. A relay
leaves its runner before it is deleted, because the callback it releases can hold
the last reference to the window that owns the runner. Keep
queued delivery and lifetime ownership together (`gui/tasks.py`); see
`tests/gui/test_gui_tasks.py` for affinity and destruction regressions.

Screen lookup and wrapper lifetime belong to `gui/screen_guard.py`. Use
`screen_for(widget)` instead of `QWidget.screen()` or `QWindow.screen()`;
application startup installs the shared guard and pins screen wrappers. Window
sizing must reuse this owner rather than create another wrapper-lifetime policy.
These ownership rules do not certify every native Qt/platform failure mode.

Project opening prepares detached core objects through `ProjectPreparation` and
the existing `TaskRunner` before clearing active state. Its QObject-bound handlers
ignore late results after cancellation. The existing bulk-load guard blocks
reentrant opens, defers close, and cancels a standalone new-project request during
preparation. Internal restore consumes prepared owners; source and item restore
retain their marked partial-load behaviour after application starts.

## Keeping the GUI responsive

Distilled from the 2026-07 responsiveness programme (PRs #214–#226). Every
pattern below points at its canonical implementation — copy those, don't
re-derive.

**Keep startup small.** Show the splash before importing plotting, fitting,
and optional analysis tools. Measure time to the on-screen splash and usable
project window in fresh processes on a native backend, and check first-use
latency for any work moved out of startup.
Startup imports widget definitions and prepares the plot fonts in a
`TaskRunner` before any figure exists. Keep widget construction, Qt font
registration, and user plugin execution on the GUI thread. Startup imports
must avoid creating widgets, figures, and other thread-affine Qt objects.

PyInstaller gives Matplotlib a new configuration directory at each start. The
launcher replaces it with `matplotlib` in the local application-data folder so
frozen builds reuse the font list. Set it before anything imports Matplotlib.

On macOS, Matplotlib builds its first font list from `system_profiler`, which can
take over ten seconds. `register_matplotlib_fonts()` answers that query from
CoreText while Matplotlib's font manager is first imported. Call it before any
other import of `matplotlib.font_manager`.

PySide reads the source of every module imported after it, to decide which
modules keep their own `__feature__` naming. `gui/utils/pyside_features.py`
answers for Asymmetry, Matplotlib's backends and libraries that never name
PySide6. Packaged builds have no source, so without this a plugin's choice
would reach the application. PySide 6.8.3 to 6.10.1 also miss modules imported
while another import runs, so the default naming of Asymmetry and Matplotlib's
backends is recorded as the import system looks for each module. Plugins and
other modules still get PySide's own check. Add a library there only when none of
its Python files name PySide6, and keep the launcher's call ahead of its other
imports.

Keep SciPy, h5py and iminuit out of the first project paint: import them in the
function that uses them. The launcher then loads h5py and `NUMERICAL_MODULES`
in the background, with the libraries for opening and fitting a run first.
Import one only on the path that needs it, because a GUI-thread caller waits
for a library that is still loading. A polynomial fit must also resolve its
root solver in the fit worker before a result label can need it.

Measure startup changes with `tools/benchmark_startup.py`, a separate baseline
checkout and an environment outside both checkouts. Leave out Asymmetry and its
development extras, which add imports that users do not have:

```bash
UV_PROJECT_ENVIRONMENT=../bench uv sync --frozen --no-install-project --extra all
../bench/bin/python tools/benchmark_startup.py --baseline ../baseline
```

Every round also launches the baseline a second time. Accept a saving only when
it exceeds the `largest` identical-code difference and most pairs are faster.
The repeat measures variation between launches, not between checkouts. Use six
pairs or a multiple of six to balance the launch order. Each record gives the
wall and CPU time of every startup stage. `--mode` selects a warm or empty font
cache, a run opened and fitted as soon as the project paints, or two packaged
executables. `--help` describes each mode. Keep the desktop idle, and trace
imports in a separate run.

**Know the cost model.** Everything wrapped in `perf_timer`
(`core/utils/perf.py`) — loading, `resolve_effective_grouping`,
`apply_grouping_aligned`, deadtime preparation, `reduce_grouped_asymmetry`,
`build_grouped_time_domain_datasets` — is O(detectors × bins): tens to
hundreds of milliseconds per call at ROOT/HIFI scale, with GB-scale transient
allocations. By definition, none of these may be called from a per-event slot.

**The event-frequency rule.** A slot wired to a per-keystroke, per-spin or
per-mouse-move signal may only read widgets and build plain payloads. Anything
heavier defers to a debounced worker: the grouping preview
(`windows/grouping/preview_pane.py`) is the reference — 300 ms single-shot
restart timer, latest-wins pending slot, single-flight worker, generation
counter to drop superseded results. For drag-cadence work, the moments readout
uses the same shape at 30 ms with the expensive finisher (bootstrap errors)
run once on release (`moments_drag_finished`). If you find yourself calling a
resolve/reduce function synchronously in a signal handler, stop.

**Cache derived results keyed on content, not on events.** The
`ReductionCache` (`gui/utils/reduction_cache.py`) is the pattern: a
byte-budgeted LRU whose key embeds *everything the computation reads* — the
grouping digest plus every digest-invisible field (alpha, per-detector t0
overrides, `good_frames`, …). Key-embedded content means grouping edits can
never serve stale data, with no invalidation choreography to get wrong; entry
lifetime rides a `weakref.finalize` on the run. When you add such a cache,
every key component the digest omits gets its own "change only this field →
must recompute" test — that test family caught two real staleness bugs during
implementation.

**Repopulating a table? Block its signals.** `itemChanged` connected to
dirty-tracking or preview refresh turns a 4-column × N-row repopulation into
4×N recomputes. Wrap the population in `QSignalBlocker` and have the caller
trigger the refresh explicitly, exactly once (`_populate_group_table` in
`windows/grouping/dialog.py`).

**Don't paint what isn't visible; paint once when you do.** A hidden panel's
sync updates bookkeeping only and defers `plot_*`/rasterisation to view entry
(`_render_frequency_spectra`'s visibility gate). Completion paths use
`draw_idle()`, never `draw()`; and resolve axis limits before drawing, not
after, so no draw is ever "one view behind" a pending reframe (`PlotPanel`
resolves x through `AxisLimitPolicy`, decimates and supplies lazy y-bound
callbacks for that window, then draws once — see `_resolve_x`/`_apply_limits` in
`panels/plot_panel.py`).
The policy evaluates those callbacks synchronously only for Auto axes,
unframed axes, or changed quantities; panels do not duplicate that decision.

Time-domain plots publish an owned `TimePlotView`: copied display arrays,
per-axis bound providers, and artists for that publication. Axis-limit controls
reuse it; data, masks, grouping, bunching, frames, labels, annotations, and fit
changes use the normal plot entry points to publish a replacement. A viewport
update never hashes mutable analysis arrays or treats their identities as
revisions. Only the active publication is retained, including its full-resolution
readout arrays. Connector geometry is selected again for the final axes width
and output resolution, independently of the marker/error-bar budget.

**Publish project state in bounded GUI phases.** Project open prepares
acquisitions with `TaskRunner`. The same `ProjectPreparation` dialog owns
publication: `apply_phases()` installs browser rows and restores workspace
panels on separate event-loop turns. Cancellation during preparation leaves
the outgoing project intact. Once application begins, cancellation keeps the
installed runs and marks the project incomplete. Additions to the browser
use `DataBrowserPanel.batch_updates()` to avoid per-row table rebuilds.
`QApplication.processEvents()` inside a loop is banned by the harness.

**Session state snapshots hold analysis results by reference.** A panel's
`get_state()`/`restore_state()` pair is usually *both* the project-persistence
format and the per-switch session snapshot — the fit panel calls it on every
run switch and deep-copies the result several times. So a state dict must
carry a large analysis result as an immutable handle whose `__deepcopy__`
returns `self` (`gui/panels/fit/wizard_cache.py::WizardCacheEntry`), and
serialise only at the persistence boundaries — the fit slot's `ui_state` and
`collect_project_state` — in a *bounded* form (curves strided to
`PERSISTED_CURVE_MAX_POINTS`, arrays whose summary statistics are already
stored dropped). Serialising a cached Fit Wizard recommendation inside
`get_state()` cost 3.0–5.4 s per run switch on a 90k-bin run (two
serialisations, a deserialisation, two deep copies of a 225 MB payload, plus
the GC pauses its garbage triggered) and wrote that payload into the project
file for every fitted run; by reference plus a compact boundary the same
switch is back at its ~0.1 s baseline and the stored payload is 0.9 MB.

**Synchronous semantics without the freeze.** When a call site needs
completed-when-returned behaviour, run the compute on a `TaskRunner` worker
while the GUI thread waits in a nested `QEventLoop`
(`_load_paths_with_progress`; the data browser's `_start_combine`) — and join
the worker before returning, since the nested loop can exit before the queued
`thread.quit` lands.

**Teardown is part of the design.** `TaskRunner` parks still-running workers
with the process-level reaper when a runner is destroyed without `shutdown()`
(`tasks.py`, the `destroyed`-net) — but do not lean on the net: call
`shutdown()` from `closeEvent`, and on a `QDialog` also from `reject()` (the
Close button bypasses `closeEvent`). Any threading change must pass the
stress protocol: N consecutive parallel runs of the affected test files on an
otherwise-idle machine — a single green xdist run is not evidence (the first
attempt at threading the alpha estimate passed one and crashed ~40% of the
time).

The application owns its top-level `ProjectShell` and sets `WA_DeleteOnClose`:
an accepted close destroys the widget tree before the event loop returns. A
cancelled close retains the tree and its projects. Startup smoke uses this same
event loop and `aboutToQuit` sequence. Custom Python layouts construct their own
`QWidgetItem` objects so Python retains item ownership until the layout releases
them; native-created items can be deleted while Python size callbacks still refer
to them during teardown. Never mask those callbacks with validity filters.

**Measure before and after.** Wrap new expensive core functions in
`perf_timer`; quantify with `tools/perf_benchmark.py` — on a quiet machine
only (a contended baseline once inflated our numbers 2–6×). Pin the win with
invocation-count regression tests (monkeypatch a counter on the expensive
function, drive the real user action, assert the exact count) — they are what
keeps a fixed path fixed.

**Dots with error bars go through `add_errorbar_dots`.** `Axes.errorbar`
builds one `Path` per point for the bars (`vlines` → `LineCollection`), which
at the interactive 4 000-point display budget costs 40–90 ms per trace on
every run switch, pan tick and redraw. `gui/utils/errorbar_dots.py` draws the
same picture as a marker-only `Line2D` plus one single-path, NaN-separated
`LineCollection` (~1 ms), keeps the errorbar legend glyph through a registered
handler, and keeps the bars out of the `loc="best"` legend search (a Line2D's
vertices are scored per candidate position; a collection's are not).
`plot_panel._plot_errorbar_masked` is the one time-domain call site; pinned by
`TestSwitchCostPins` in `tests/gui/test_plot_panel.py`.

**A run switch hands out one crop object.** `MainWindow._get_fit_dataset` is
memoised per source dataset (key: identity of the three data arrays and the
run, bunch factor, fit range; lifetime on a `weakref.finalize`; metadata
refreshed on every hit because field overrides are edited in place). The
same object then hits every identity-keyed memo downstream —
`GlobalFitTab._grouped_mode_context` (whose key carries the member arrays'
ids, because re-reductions *reassign* a dataset's arrays in place) — and
`GlobalFitTab.set_current_dataset` is a no-op for the object it already
holds. Before this, one switch rebuilt the same run's grouped count domains
four times. `_update_selected_datasets` also no longer re-binds the *leaving*
run when a single-run switch is in progress (`dataset_selected` follows and
binds the new one). Pinned by `tests/gui/test_run_switch_responsiveness.py`.

**Hidden fit surfaces don't track the selection.** The multi-group fit
window rebuilds FFT-seeded per-group tables on every bind (~25 ms); while it
is swapped out of the fit dock, `MainWindow._grouped_fit_surface_active`
gates its dataset/member bindings and `_sync_fit_dock_mode` re-binds both on
entry — the same shape as the hidden frequency panel's render gate.

**Garbage collection runs only on the GUI thread.** A reference cycle can hold
a widget: a kept exception's traceback holds the locals of every enclosing
paint or layout call. Collected on a worker thread, the widget's Python wrapper
is released there while Shiboken defers the C++ deletion to the GUI thread, and
an event delivered in between crashes the process. `app.main()` creates
`gui/utils/memory.py::GuiThreadCollector`, which disables automatic collection
and collects the due generation from a GUI-thread timer. Never call
`gc.collect()` or `gc.enable()` in worker code. Reference counting still frees
objects on whichever thread drops the last reference, so workers must not hold
widgets. Spawned fit processes keep Python's automatic collection. Cyclic
garbage from every thread waits while the GUI thread is blocked, so a long
synchronous call also raises peak memory.

**Full garbage collections are settled after loads, not during switches.**
A loaded session holds ~270 k collector-tracked objects; CPython's
generation-2 collection re-scans all of them (35–110 ms) and the per-switch
allocations trigger one every couple of switches. `gui/utils/memory.py::
settle_memory` collects once and `gc.freeze()`s the survivors;
`MainWindow._schedule_memory_settle` coalesces it onto the event-loop turn
after every bulk load, project open, clear-all and tab close (each settle
unfreezes first, so earlier survivors that have died are reclaimed).
`ASYMMETRY_GC_FREEZE=0` disables it. Reference counting is untouched.

**Async results must be awaited by everyone who needs them.** A faster GUI
path exposes latent races: an explicit Compute FFT (or an overlay
auto-compute) issued while a view-triggered recompute was in flight for the
same run used to report itself done immediately, and the in-flight result was
cached under whatever recipe the explicit compute had just installed. The
ensure path now parks behind in-flight keys (`_await_frequency_recomputes` /
`_notify_frequency_recompute_done`) and re-enters when they land, and a
completion whose recipe snapshot no longer matches is dropped as superseded.
When you speed a path up, re-run the async suites several times.

**Trace a run switch with wall-clock wrappers, not cProfile.** cProfile drops
the frames Qt dispatches (slots reached from a C++ signal emission never
appear under their caller), so its cumulative view of a selection change is
misleading. `tools/trace_run_switch.py` opens a project in a live
`MainWindow`, selects runs through the real browser path and prints a
per-switch call tree of the pipeline (plot build, draw, fit-panel binds,
grouped context, GC pauses, deferred event-loop turns). Run it on the real
display (`QT_QPA_PLATFORM` unset) for numbers that include Retina
rasterisation.

`gui/exports/` holds what each surface exports: `main_plot`, `trend` and
`global_fit` each read one panel or window, as its `exports`, and hand plain
data to the writers. Add export controls there, not to the panel.

Exports of a figure as an editable folder go through `start_export`
(`utils/plot_export.py`), which owns the save dialog, the destination check, the
preview window and its worker; the exporter supplies how to capture plain data and what to write. File-name helpers
and the results dialog live there too. `utils/figure_export.py` adds the
format choice, the replacement question and the trash for matplotlib folders; a snapshot
such as `utils/plot_figure.py` writes the data and returns a `figure_export.Figure`.
`utils/gle_export.py` adds the GLE build and compile. `gui.utils.gle_figure` constructs independent gleplot figures
with copied configurations; workers never use gleplot's current-figure API.
`ExportPreview` (`windows/export_preview.py`) owns the export task and PDF
buffer. Closing a project closes its previews and cancels their tasks through
`close_export_previews`.

## What the harness enforces

`python tools/harness.py structural` fails fast on:

- **No second `*LimitField`** class outside `widgets/axis_limits.py`.
- **No direct `FigureCanvasQTAgg(`** construction outside `widgets/mpl_canvas.py`.
- **No bespoke `QThread(`** in `gui/` outside `tasks.py`.
- **No bespoke `*CollapsibleSection`** class, and no import of the removed
  `collapsible_section` module — use `PanelSection`.
- **No raw hex-colour literal** in `gui/` outside `styles/` (allowlisted
  specialist palettes excepted) — use a `tokens` value.
- **No literal-pixel geometry** (`setFixed/Minimum Width/Height/Size` with an
  int literal >= 24) outside the design-floor allowlist — use `metrics`.
- **No `QApplication.processEvents(`** in `gui/` outside the `app.py` startup
  allowlist — use `TaskRunner`, the chunked progress runner, or a nested
  `QEventLoop` (see "Keeping the GUI responsive").
- **No `QTimer.singleShot(delay, context, slot)`** in `gui/` — use
  `call_soon`.
- **No nonempty string or f-string literal as the save dialog's default path**
  in `gui/` — use `default_export_path` or `default_project_path`.
- **Test files** live under a sanctioned `tests/<subpackage>/`.

When a review comment exposes a new rule, encode it here and in
`tools/harness.py` so the next agent discovers it.
