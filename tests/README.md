# Test Layout

`tests/` mirrors `src/asymmetry/`'s layer boundaries. Every test file lives in
the subpackage matching the layer it exercises, so coverage for a module is
easy to find without a repo-wide grep.

## Subpackages

- `tests/core/` — pure `asymmetry.core` analysis: fitting, fourier, transform,
  representation, simulate, instrument, and similar. No Qt, no `asymmetry.gui`.
- `tests/figure_export/` — `asymmetry.figure_export`: the scripts it writes and
  the process that runs them. No Qt.
- `tests/gui/` — anything that imports `PySide6` or `asymmetry.gui`, or is
  marked `pytest.mark.gui`. This is most of the suite (GUI tests pay the
  per-test `MainWindow`/widget cost the fast tier is designed to avoid).
- `tests/io/` — loaders and file-format adapters (`asymmetry.core.io`), not
  gui.
- `tests/project/` — the `.asymp` project schema (`asymmetry.core.project`),
  not gui. In practice most project-schema tests also exercise GUI save/load
  flows and therefore live in `tests/gui/` instead — see the placement rule
  below.
- `tests/tools/` — tests of repo tooling: `tools/harness.py`, packaging
  (`tools/branding.py`, Windows installer), and lint-guard tests that
  check source text for a convention (design-token/hex discipline, app-import
  smoke checks that assert on structure rather than runtime GUI behavior).
- `tests/integration/` — genuinely cross-cutting end-to-end tests that do not
  belong to one layer. Used sparingly; prefer `core` when a test could go
  either way.
- `tests/negmu/`, `tests/docs/` — already-organized subpackages
  (negative-muon analysis, documentation checks). Follow their existing internal conventions.

## Placement rule

Classify by import surface, in priority order:

1. **tools** — content is about `tools/harness.py`, packaging, icons, or is a
   static lint-guard reading source files as text.
2. **gui** — imports `PySide6` or `asymmetry.gui`, or carries
   `pytest.mark.gui`. This wins even if the file also touches `io`/`project`
   (most GUI panel tests load corpus data or project files as part of the
   scenario).
3. **io** — not gui, imports `asymmetry.core.io` / loaders.
4. **project** — not gui, imports `asymmetry.core.project` (the `.asymp`
   schema).
5. **figure_export** — imports `asymmetry.figure_export` and nothing above.
6. **core** — everything else: pure `asymmetry.core` analysis.
7. **integration** — reserve for tests that are genuinely cross-cutting and
   don't fit one layer.

When adding a new test file, place it beside the layer it exercises using this
same priority order — don't default to `tests/integration/` just because a
test touches more than one module.

## Which tests to write

Cost comes from what a test builds, not from how many tests there are. Most cases
take milliseconds. Those that build a `MainWindow` are about a tenth of the
standard tier and half of its running time.

**One behaviour, one owning test, at the lowest layer that shows it.** Before adding
a test, look for one that covers the behaviour and extend or parametrize it.

| What changed | Where its test goes |
|---|---|
| A number, model, parser or decision | `core`, `io` or `project`, without Qt |
| What one panel or dialog shows or emits | That widget on its own |
| Wiring between panels, menus, project state and the window | One `MainWindow` test per connection |

- A bug fix adds one regression at the layer that held the bug. Add a second at
  another layer only if that layer was also wrong.
- Parameter grids belong in `core`. A GUI test uses one representative case, plus one
  for each branch in the GUI code itself.
- Assert what a user or caller can observe, not private attributes or call order.

There is no limit on the number of tests, or of `MainWindow` tests. If a feature needs
the whole window to be tested, consider extracting the panel or controller first.

**Time budget.** Aim for under 1 s per case, measured with `--durations=15` on a
focused run. Above 5 s, first try fewer points, runs, seeds or windows that still fail
on the defect. If the cost is real, say in the pull request what it buys.

Pull-request CI fails a test whose body takes over 20 s, even if it passes. Hosted times for
the same test often double between runs, so keep a new test well below that. If a
cheaper version would miss the defect, add `@pytest.mark.time_limit(seconds)` at about
twice the slowest hosted time. Lower or remove the marker when the test gets faster.
Local and full-suite runs do not apply the limit; to try it, add `--time-limit=20` after `--`.

**Fixture time** is not counted, because a shared fixture is charged to whichever test
runs first. It is still paid more than once: idle workers take queued cases, and each
worker builds a module's fixtures again. Aim for module fixtures under 5 s as well.

GUI tests that only show or apply a Global Fit Wizard recommendation load a recorded one
from `tests/core/wizard_recordings.py`. Tests in `core` run the search itself, and
`test_global_fit_wizard_trend.py` checks that it still gives the recorded answers. When
the answer changes on purpose, run `python -m tests.core.wizard_recordings` and commit
the files it writes to `tests/fixtures/wizard_recordings/`.

| Marker | Use it when | Runs in |
|---|---|---|
| none | By default | fast (non-GUI, non-I/O), standard, full |
| `skip_fast` | Measured time is too long for the inner loop and a smaller check of the behaviour stays in fast | standard, full |
| `slow`, `integration` | The maintainer agrees that pull requests need not run it | full, nightly and before each release |

The nightly and release runs have no reference programs and no corpus, so tests that
need them skip there whatever their marker. Run those by hand when related code changes.

Every scientific model keeps at least one quick check in the standard tier. Put
markers on the narrowest scope. During related work, run `skip_fast` tests by naming
their file or `::test_name`.

**Removing a test.** Remove or merge one only when another test fails for the same
defect. Show this by breaking the code and watching the remaining test fail, and
name both tests in the pull request. Tests against an analytic result, a published
value or another program stay unless an equal or stronger check replaces them. A test
for deleted behaviour goes with that behaviour.

Look for savings in the slowest cases first. Removing fast tests saves almost nothing.

## Conventions

- Name files `test_*.py`; mirror the feature name from the module under test
  where practical (`test_transforms.py` covers `asymmetry.core.transform`, and
  so on).
- Every subpackage directory needs an `__init__.py` (this is why `tests/` is
  itself a package — bare directories break collection/imports).
- Keep `tests/conftest.py` and `tests/_qt_helpers.py` at the `tests/` root —
  the session `QApplication`, the autouse Qt-cleanup fixture, and the
  `--shard` option are global and every subpackage depends on them.
- If a test needs to import from another test module, import it from its full
  path, e.g. `from tests.core.test_parameter_model_identities import
  EUO_NU_T_TREND`, not a bare `tests.test_...` (there is no such module once
  files are organized into subpackages).
- `Path(__file__)`-relative fixture/source lookups must count parents from the
  file's actual subpackage location, not from the old flat `tests/` root — a
  file one directory deeper needs one more `.parent`/`parents[N]` step to reach
  the same repo-root-relative target.

## Tiering and CI are unaffected by this layout

`--tier`/`--subset` select tests by pytest marker and `--shard` by recorded file
duration (see `tests/_sharding.py`), not by directory, so this
subpackage layout is transparent to the harness. CI's `tests/**` path filters
and `testpaths = ["tests"]` in `pyproject.toml` already match subdirectories
recursively, so no CI or `pyproject.toml` pytest-config changes were needed
for this reorganization (only the Ruff `per-file-ignores` keys, which are
literal per-file paths, needed re-pathing).

## Stylesheet in GUI tests

GUI tests use the application's palette and fonts but not its stylesheet, which
triples the cost of building a `MainWindow`. Mark a test `styled` when it reads
geometry, size hints, scroll positions, rendered pixels or stylesheets. The marker
works on a test, a class or a module's `pytestmark`. `structural` rejects an unmarked
test that makes such a call itself or through a helper in its own module. It cannot
see helpers imported from other modules, so mark those tests yourself. Prefer
per-test marks in files with many `MainWindow` tests.

## Optional external comparisons

Set `ASYMMETRY_MUSRFIT_DATA` to musrfit example data to enable PSI file checks.
Set `ASYMMETRY_MANTID_SOURCE` to the pinned Mantid source checkout for the
standalone MaxEnt pulse-response comparison. This executes the external START
module in a separate candidate Python process, not installed MuonMaxent. The
checkout/module identity and pulse/origin settings are in
`tests/fixtures/reference_cases/pulse-source.json`. Unset configuration skips; a
configured missing/modified module, wrong checkout, broken import, timeout, or
invalid output fails. Independent analytic pulse checks remain always available.

The synthetic deadtime comparison requires `musrfit` on `PATH`, version 1.12.1
at revision `708f777b` (reference run: ROOT 6.40.04), with HDF5 NeXus support.
It loads each generated file through Asymmetry and compares corrected grouped
and binned counts against musrfit's exported values and error convention.
Run it with `python tools/harness.py test -- tests/io/test_deadtime_reference_programs.py`;
it is marked `integration`, so the standard tier excludes it. Uninstalled executables skip; a selected executable with a wrong version/build
or failed command fails. All files, including musrfit's
startup settings, are generated in test temporary directories; no external
measurement data are needed.

The synthetic PSI interval comparisons need musrfit 1.12.1, revision
``708f777b`` (reference ROOT 6.40.04), on ``PATH``. Run
``python tools/harness.py test -- tests/io/test_psi_good_intervals.py tests/io/test_psi_root_reference_program.py``.
Native cases are marked ``integration``; they compare tagged raw-bin membership,
explicit and omitted data intervals, counts, timing, and Poisson errors without
external acquisition files. They skip when uninstalled; selected version/build mismatches fail.

For acquired modern LEM, FLAME, and HiFi ROOT comparisons, point
`ASYMMETRY_MUSRFIT_DATA` at the full musrfit revision `708f777b` checkout's
`doc/examples/data`, then run
`python tools/harness.py test -- tests/io/test_psi_root_examples.py`.
The optional cases also read sibling tutorial data in that checkout, in place.
They compare omitted and matched explicit selections, exact counts, timestamps,
and positive-count F/B errors; no acquisition data are copied into this repository.
Cases skip when the optional ROOT dependency or their external example is absent.

The same locator enables ``tests/io/test_legacy_root_v4.py`` for genuine
serialized TLemRunHeader v4 in ``lem08_his_2279.root`` and the registered
sibling ``../BMWlibs/data/lem09_his_0916.root``. Loader cases verify all stored
arrays, numeric calibration, units, identities, and availability. Native
integration cases compare NPP/PPC selected counts, times, and positive-count
F/B values/errors with file and explicit t0. PPC checks cover stored observations
under the counting-error convention, not physical correction uncertainty.
Always-on boundary tests use independently authored fields, not serialized-v4
fixtures. The installed reference writer emits v5; no safe synthetic serialized
v4 fixture is supplied, so genuine-v4 decoding skips without the external files.

The synthetic NeXus good-time comparison uses musrfit 1.12.1, revision
``708f777b``, on ``PATH``. Run
``python tools/harness.py test -- tests/io/test_nexus_good_time_reference.py``.
It matches explicit selected raw channels, counts, and Poisson errors, and
separates integer channel timestamps from exact NeXus time-zero calibration.
The integration cases skip when uninstalled; selected version/build mismatches fail.

### Recorded cases and fresh execution

Analytic identities, published numerical anchors, and recorded native outputs are
separate evidence classes. Default tests replay owned synthetic cases without
reference installations, network, or private input. Recorded execution is never
reported as a fresh native run. The small JSON format extends the existing PSI
fixture: case/evidence identity, actual binary/build, hashed complete input,
selection and settings, native status/output, convention mapping, independent
anchor, precision/tolerances, and limits. The fixture reader validates provenance,
hashes, finite JSON transport, and tolerance bounds; operation tests check actual
counts, ratio/variance arithmetic, all three fit observations/objective, and all
native phase bins including the unrotated endpoint.

The musrfit suite locator accepts explicit commands through `ASYMMETRY_MUSRFIT`
or `ASYMMETRY_MUSRT0`, otherwise PATH. Once selected, exact version/build mismatch,
command/import/parser failure, timeout, empty output, and numerical disagreement
fail; they do not become absence skips. Native subprocesses have bounded timeouts
and use temporary authored settings. Fresh integration cases are excluded from
the standard tier but run when explicitly selected through the harness:

```sh
python3 tools/harness.py test -- tests/io/test_psi_root_reference_program.py tests/io/test_constant_reference_program.py -n 4 --dist loadfile
```

Fresh manual-phase execution requires both `ASYMMETRY_MUSRVIEW` and
`ASYMMETRY_ROOT` pointing to musrview 1.12.1/root6/708f777b/ROOT6.40.04 and
ROOT 6.40.04. The exact musrview binary must match the recorded hash. Run
`python3 tools/harness.py test -- tests/io/test_manual_phase_reference_program.py -n 4 --dist loadfile`.
It executes complete type-0 requests and extracts observed coefficients through
ROOT's public canvas interface. It preserves the final-bin discrepancy and does
not certify full Fourier amplitude/error agreement. It never substitutes a Python
rotation for the native phased output. See `tests/fixtures/reference_cases/README.md`
for input/output precision and reproduction. No test installs or activates reference
software during collection. Keep numerical thread counts at one and run one suite
at a time; native musrfit fits also declare `--use-no-of-threads 1`.

## User-state isolation

Only `gui`-marked tests activate Qt fixtures. They receive per-test temporary
settings in both user and system scopes, a temporary app-data directory, and a
fresh cached fit-time store. Every test receives an isolated plugin directory.
These locations are also independent across xdist workers; no user's HOME is
redirected for isolation.

Request the root `qapp` fixture for Qt access. Module-local `qapp` fixtures and
direct `QApplication` construction are rejected by structural checks. Use `QSettings()` under the GUI fixture or an
explicit temporary file with `IniFormat`; never construct settings from
organisation/application names. App-data users call
`gui.utils.app_data.app_data_dir()`, which tests patch once for all consumers.
Core-only harness runs do not import Qt through autouse fixtures. GUI teardown
asserts that no top-level widget survives after closing and deferred deletion;
close errors fail the test that caused them. It also releases the modifier keys and
mouse buttons of simulated input, which Qt otherwise reports as held in the next test.

Qt ignores `QMessageBox.setWindowTitle` on macOS. The `qapp` fixture calls
`tests._qt_helpers.keep_message_box_titles()` so that tests can identify a message
box by its title on every platform; a script run in a subprocess calls it itself.
Titles passed to the `QMessageBox` constructor are not covered.

## Documentation-gate regressions

Run `python3 tools/harness.py test -- tests/tools/test_docs_build.py tests/tools/test_docs_screenshot_refs.py tests/tools/test_release_workflows.py -n 4 --dist loadfile`.
The gate tests invoke real Sphinx on bounded synthetic trees with the shared
policy. They cover authored/autodoc markup and references, native unknown and
multiline warnings, exact registered image omissions, complete publishing assets,
permitted corpus placeholders, cold offline inventory handling, process failures,
fresh mode switching, page budgets, and actual workflow publication dependencies.
No corpus, screenshot capture, or network access is required. Existing screenshot
registry/completeness and watchdog fixtures retain their own focused coverage.

## Maintenance-ratchet regressions

Run `python3 tools/harness.py test -- tests/tools/test_harness_maintenance.py tests/tools/test_owned_probes.py tests/tools/test_structural_ci.py -n 4 --dist loadfile`.
Synthetic source trees and real temporary Git repositories exercise the production
harness entry, exact 999/1000/1001 boundary, LF/CRLF counting, same-size edits,
new/deleted/renamed/copied files, staged/unstaged/committed changes, baseline
lowering and restoration across commits, bootstrap integrity, missing/shallow
bases, merge checkouts, semantic probe substitutions, alias/shadowing proofs,
external boundaries, actual CI configuration, and read-only behavior. Scope and
proof limits, baseline remediation, and explicit base selection are described in
`docs/HARNESS.md`. Snapshot success does not establish the change gate.

## Distribution checks

`tests/tools/test_distribution_smoke.py` uses small synthetic archives and fresh
stdlib-only fixture venvs to reject inconsistent metadata, missing resources,
broken imports/entrypoints, altered artifact bytes, and source-path leakage.
The real build/install smoke runs separately in CI on Python 3.11, 3.12,
3.13, and 3.14, with constrained and ordinary dependency resolution. Fresh environments
exercise core, GUI with HDF5/ROOT, agent, and full end-user profiles; optional
dependency isolation and real reader/plot/export/launcher operations are checked.
See `docs/HARNESS.md` for commands and the native-runtime/GPU coverage limits.

## Explicit corpus grouping

Corpus checks use `tests.corpus.corpus_path` and skip without
`ASYMMETRY_CORPUS_ROOT`. An all-zero table remains invalid outside the
[verified single-period NeXus V1 EMU and HiFi layouts](../docs/reference/loading_data.rst#all-zero-legacy-emu-and-hifi-grouping).
Scientific tests that need explicit memberships call `authored_grouping_copy`
with the requested groups and a per-test temporary directory. This fixes the
analysis input independently of any import default and supports acquisitions
outside the fallback scope. The EMU 96-channel checks choose channels 1–48 and
49–96 as their two groups. The 32-channel RF scan checks choose channels 1–16
and 17–32. Export wiring requires separate evidence. The copy changes only
the grouping declaration and preserves acquired counts, timing, exposure,
deadtime, and any existing ICP sidecar. Ordinary loading binds the new
container bytes, and the original corpus stays immutable.
Mark corpus I/O cases `io`, including classes or functions in mixed modules,
so the fast tier retains synthetic mathematics without reading optional files.
Configured-corpus results are reported separately from public CI results.
