# Releasing

Releases are agent-proposed, human-confirmed, and machine-executed. The
mechanical work — version bump, changelog roll, tag, Python and desktop builds,
PyPI upload, GitHub release, and docs deploy — is automated. The maintainer
authorises the release and approves the protected PyPI deployment.

## How a release happens

1. Someone (usually an agent — see the guidelines below) proposes a release
   and the maintainer confirms the bump kind.
2. The **Cut release** workflow is dispatched:

   ```bash
   gh workflow run cut-release.yml -f bump=minor      # or patch / major
   gh workflow run cut-release.yml -f version=0.7.0   # explicit override
   ```

3. The workflow refuses to run unless the `CI success` check is green on
   `main` HEAD. This pre-flight check is an early refusal; publication is gated
   separately on the exact tagged commit. Before changing the version, the workflow
   runs `uv lock --check` to catch unrelated dependency drift. Resolve any mismatch
   in a reviewed change before retrying. It then runs `tools/release_prep.py`, which bumps
   `pyproject.toml`, promotes `[Unreleased]` in `CHANGELOG.md` to
   `## [X.Y.Z] - <date>`, writes the same version and date to `CITATION.cff`,
   and prints the promoted section in the run summary. The workflow runs `uv lock`
   and `uv lock --check` to record and verify the new version in `uv.lock`.
   It includes the lockfile in the `release: X.Y.Z` commit
   to `main` and pushes the `vX.Y.Z` tag atomically.
4. The tag push triggers `release.yml`, which builds and checks the Python
   distributions, macOS DMG, and Windows installer.
   `release.yml` checks that the tag matches `pyproject.toml` and the changelog
   was rolled. Its macOS and Windows builds run alongside the reusable full
   Linux test suite on the triggering commit. Publication
   requires all six test shards and both artifact builds to succeed for that
   commit. The exact Python candidate also passes the installation matrix
   below. After maintainer approval in the
   `pypi` environment, Trusted Publishing uploads the checked distributions.
   Only then does the workflow publish the GitHub release, including Python
   artifacts and their records, and dispatch `docs-pages.yml` at that tag.

The Cut release workflow owns the release commit and tag. `pyproject.toml`
supplies `asymmetry.__version__` via package metadata. The release workflow
checks that the tag agrees with the package version.

## Software citation and Zenodo

1. Before dispatching Cut release, confirm the repository is enabled in Zenodo's
   GitHub integration and validate `CITATION.cff` with `cffconvert --validate`.
   Check the tagged copy against the CFF schema as well, and confirm its `version`
   and `date-released` agree with the tag and changelog heading. The changelog
   and citation use the date Cut release creates the tag. Leave the DOI field
   absent until Zenodo assigns a version DOI.
2. After Zenodo archives the published GitHub release, resolve the version DOI
   and verify the record's title, author, version and AI-use disclosure in the
   description. Add the copyable citation with the author, title, version,
   release year, Zenodo and version DOI to the **Citing Asymmetry** section of
   the README on `main` and to the GitHub release notes. Keep the archived tag
   intact. Follow the
   [Zenodo citation file guide](https://help.zenodo.org/docs/github/describe-software/citation-file/).

## Non-publishing rehearsals and retries

Run validation and both artifact builds on a branch without creating a release:

```bash
gh workflow run release.yml --ref <branch>
```

Both publishing jobs run only for a tag push; a manual dispatch skips them and
does not dispatch documentation deployment. The rehearsal exercises the Python
candidate and installation matrix, full test suite, and both native scientific
acceptance jobs. It reads the version from `pyproject.toml` for artifact names.
Release runs do not cancel each other.

For a failed tag run, use **Re-run failed jobs** on that run to retain its event
and commit. Build artifacts expire after one day; after that, use **Re-run all
jobs** so both builds upload fresh artifacts. GitHub permits re-runs for 30 days.
For an older run or a failure needing code changes, fix `main` and propose the
next patch release. Never move or delete the failed tag. Its version heading
remains in the changelog even though no GitHub release was published.

## PyPI identity, approval, and candidate

The pending PyPI publisher uses project **Asymmetry**, owner **BenHuddart**,
repository **asymmetry**, workflow filename **release.yml**, and environment
**pypi**. Verify those saved fields in the PyPI account's publishing settings
before the first release. A pending publisher does not reserve the project name.
Commands and imports remain lowercase: `pip install asymmetry`,
`import asymmetry`, `asymmetry`, and `asymmetry-gui`.

Configure the repository's `pypi` environment before publication:

- Required reviewer: `BenHuddart`. Allow the maintainer to approve their own
  deployment, since the release may be initiated by that maintainer.
- Selected deployment policies: exactly one **tag** pattern, `v*`; no branches.
- Keep the approval gate enabled. Disable administrator bypass where supported.
- No PyPI token secret. Only the upload job receives `id-token: write`, uses the
  protected environment, and calls the pinned PyPA publishing action.

Creating or changing publishing authority requires explicit maintainer approval.
The tag preflight reads the environment and rejects a missing reviewer or broader
deployment policy. Rehearsals require no publishing environment and never request
its deployment approval. The upload job checks downloaded bytes without checking
out or executing repository build/test code. See the
[PyPI Trusted Publishing guide](https://docs.pypi.org/trusted-publishers/using-a-publisher/).

The Python candidate is built once: an isolated sdist build followed by an
isolated wheel build from the unpacked sdist. `twine check --strict` checks both
long descriptions. The release record binds their SHA256 hashes, metadata name,
version, and README to the clean triggering commit; a rendered README is retained
for review. This includes the public logo URL used by the shared README.

Eight fresh Linux jobs use those exact downloaded files: Python 3.11, 3.12,
3.13, and 3.14, each with constrained and ordinary dependency resolution. Each exercises
core, `gui,hdf5,root`, `agent`, and `all` in separate outside-checkout environments.
The probes check installed bytes and resources, the API cookbook's array fit, CLI help,
requested readers/plots/GLE generation, and installed GUI startup. They do not
exercise CUDA or the external GLE compiler. Native installers are independently
built from the same commit and retain their existing reviewed inputs and final
installed/frozen scientific checks; they are not the PyPI wheel.

The verifier requires every installation report to name the same commit and
distribution hashes and cover the complete matrix. Version, full validation,
native artifact verification, both native acceptance outcomes, and Python
candidate verification must all succeed before upload. Failure, skip,
cancellation, or an unfinished prerequisite cannot publish.

The `python-candidate`, eight `python-installs-*`, and `python-verified` Actions
artifacts retain candidate files, portable identity/checksum records, README
preview, and installation evidence for one day. Save required evidence before
expiry. Successful complete publication deletes workflow artifacts; public
Python distributions, `python-release.json`, and `SHA256SUMS` remain attached to
the GitHub release. SHA256 records establish byte identity, not signatures;
the PyPA action also publishes its OIDC attestations.

For a local candidate build, use an outer environment with `build`, `pip`,
`twine`, and `readme-renderer[md]`, from a clean committed checkout:

```bash
python tools/distribution_smoke.py --build-only --output <new-external-directory>
python -m twine check --strict <new-external-directory>/dist/*
python tools/pypi_release.py record --packet <new-external-directory> --commit <full-commit-sha>
python tools/distribution_smoke.py --artifacts <new-external-directory>/dist --output <new-probe-directory> --profile core --profile gui --profile agent --profile all
```

Repeat probes with `--resolution unconstrained` and each supported interpreter,
or use the hosted rehearsal to run the full matrix against one candidate.
A local build/install is not an index-upload rehearsal. No TestPyPI upload is
part of the non-publishing rehearsal. An index rehearsal needs separate explicit
authorisation, a separately registered TestPyPI publisher/project, and verification
of installation from the uploaded test artifact. TestPyPI has a separate package
catalogue: obtain dependencies from the ordinary index first, then install the
exact TestPyPI artifact with `--no-deps`; avoid mixing dependency resolution
across indexes.

## Publication failures and documentation timing

PyPI upload precedes the GitHub release. If upload fails, inspect PyPI before
retrying: a request may have accepted one file before failing. Never overwrite,
delete and reuse, or silently skip an existing distribution/version. If any
files of a failed publication are present, preserve that attempt and propose a
new patch version. The action deliberately has `skip-existing: false`.

If PyPI succeeded and the GitHub release or documentation dispatch failed,
rerun only failed jobs while the original artifacts remain available. Do not
rerun the successful upload. After artifact expiry or a required source change,
propose a new version; never move or delete the old tag. Preserve the partial
publication record and explain its disposition in the release issue.

Release-tag documentation is dispatched explicitly only after both publications
succeed; the repository token can trigger `workflow_dispatch` without a second
long-lived credential. Main documentation updates remain independent, with
installation commands qualified by published availability and a source fallback.
If a documentation build/deploy fails after publication, retain its failed run
and rerun that documentation workflow at the same tag. Publication is not rolled
back. The source and publishing documentation gates keep their existing asset
completeness and scoped screenshot-fallback contracts.

Before requesting final release approval, record in the coordination issue:
the reviewed source SHA, exact-candidate rehearsal and matrix outcomes, retained
artifact identities, monitoring-issue review and unresolved coverage limits,
publisher/environment identity, and the proposed version/bump with its reason.
Beta maturity does not require a prerelease suffix. Preparation, rehearsal, or
merging the workflow does not authorise a tag, release dispatch, or production
upload; wait for explicit approval of the concrete release proposal.

## Reviewed desktop inputs

`packaging/release/tools.json` selects CPython (including patch version),
supported target identities, and Inno Setup. The two platform requirements files
install the complete selected desktop dependencies, including gleplot 6.1.1 from
PyPI, and backend/packaging tools as exact, SHA256-checked wheels. They are release
inputs; `constraints.txt` and the library's flexible source-install ranges retain
their separate role. Linux core-wheel CI is also a separate required check.

Release, manual release rehearsals, and both preview workflows use the same
`release-environment` action. Each creates two fresh environments outside the
checkout, bootstraps the pinned pip wheel, installs every reviewed wheel with
`--no-deps --only-binary=:all: --require-hashes`, and checks the observed complete
distribution set. The selected pip supports these flags and installation reports;
the actual replay exercises that contract. The interpreter's bundled ensurepip
only installs the bootstrap pip; it does not resolve the release dependencies.

Only the Asymmetry wheel is built from source, with
`--no-deps --no-build-isolation` in each dedicated environment and index access
disabled. All backend tools are already installed from reviewed wheel inputs.
This is controlled build isolation through fresh environments. The local source
is outside pip's hash-mode install: its immutable commit and resulting wheel
hash are recorded separately. gleplot uses the same universal PyPI wheel on
both targets; its bytes are checked against the published SHA256. No editable
install or hidden backend resolution is used. The installed source wheel must
match its recorded hash. `pip check` and explicit evaluation
of the selected desktop extras check requirement completeness.

Run a replay on its actual native platform with the Python from `tools.json`:

```bash
python tools/release_environment.py --target macos-arm64 --output <new-external-directory>
# Windows x64 uses --target windows-x64 with its own native interpreter.
```

The output must be new and outside the source checkout. Run from a clean committed
candidate. Activate `replay-1/environment` for local packaging; CI adds its scripts
directory to subsequent steps automatically. Packaged smoke runs outside source
through the shared Python process runner, which clears Python path injection,
waits for the frozen process, and rejects a nonzero exit status on either platform. Before freezing, run with that
verified environment's Python:

```bash
python tools/release_environment.py --verify <replay-output-directory>
```

Verification rejects changed source commit, tracked source edits, untracked source/resources (including ignored native
extensions), stale input
hashes, changed distributions, wheel origins, interpreter identity, or selected
extra requirements. The two replays must have identical normalised environments.
Wheel and native installer bytes can differ between builds.

Platform icon generation writes only installer assets under `build/icons/`.
It preserves the committed runtime and documentation artwork so platform-specific
Qt rasterisation cannot change the reviewed source after its identity is recorded.

Windows requests the selected Chocolatey Inno package without forcing a reinstall
when that version is already installed, then invokes the compiler by its explicit
installation path. `--inno` first compiles a small output-disabled
probe and checks the actual compiler-engine version before compiling the installer.
It records the compiler executable and engine DLL hashes. The platform replay
records runner image, OS, and, on macOS, Xcode/SDK identities. The hosted OS image,
system frameworks/tools, fonts, and native timestamps are observed rather than
fully pinned. Neither previews nor releases promise byte-identical DMGs or EXEs;
the macOS preview uses the same macOS 15 arm64 runner selection as releases.

### Intentional input updates

1. Start a reviewed change to the relevant platform requirements and/or
   `tools.json`. Select versions for compatibility with the source ranges and
   supported native Python; do not update unrelated library ranges. The gleplot
   version must agree with the optional dependency pin in `pyproject.toml`.
2. On each affected native target, use the pinned pip to download proposed wheels
   into a new temporary directory. For example,
   `python -m pip download --only-binary=:all: --no-deps PACKAGE==VERSION -d <directory>`
   followed by `python -m pip hash <wheel>`. Inspect wheel metadata and all changed
   transitive requirements; update every affected exact pin and SHA256 explicitly.
   Review Asymmetry's backend requirements as well as runtime extras.
   Retain the selected wheel filenames and upstream identities for review.
3. Run the two fresh native replays and inspect their `observed.json` records.
   A failure is a reason to investigate and review inputs, never to regenerate or
   relax pins automatically. In particular, cross-platform resolution does not
   replace native installation and requirement checks.
4. Run focused packaging/workflow tests through the harness, structural/lint,
   standard validation, and source docs. Independently review the complete diff
   before pushing the candidate for a non-publishing `release.yml` rehearsal.
   Inspect both native build/smoke logs and the actual downloaded artifacts, then
   obtain final independent clearance before opening the PR.

Replay observations are allowlisted JSON; raw pip reports stay in the temporary
build directory. CI transports the two observation files and the Windows compiler
record separately from the binaries, with the existing bounded retention. Save
required evidence before it expires. These records describe the build environment;
they do not claim to inventory everything PyInstaller bundles or to certify the
delivered scientific workflow.

See pip's [repeatable installs](https://pip.pypa.io/en/stable/topics/repeatable-installs/),
[secure installs](https://pip.pypa.io/en/stable/topics/secure-installs/), and
[VCS support](https://pip.pypa.io/en/stable/topics/vcs-support/) contracts. Exact
constraints alone are neither an installation nor proof of a complete replay.

## Bundle and final artifact records

`packaging/release/windows-archives.json` owns the exact existing conda-forge
win-64 archive URLs and SHA256 values. Obtain proposed hashes from the channel's
[repodata](https://conda.anaconda.org/conda-forge/win-64/repodata.json.bz2), match
package version/build/filename, and independently hash downloads before reviewing
an input update. Never accept a fresh download's hash as its own expected pin.
These input bytes participate in replay identity checks and use LF on Windows.

`packaging/windows/fetch_hdf4_dlls.py <target-directory>` verifies every archive,
including reused `_download` cache bytes, before opening any archive or changing
runtime DLLs. A mismatch names the archive and expected/actual SHA256. Resolve
its origin before replacing a damaged cache entry; the fetcher never silently
upgrades inputs. Only regular direct `Library/bin/*.dll` members with unique
case-insensitive destinations are staged. Its `archives.json` records archive
identities and DLL member/content hashes. The same operation supports local
Windows setup, previews, and releases.

`tools/release_artifacts.py` owns the public records. Native workflows first run
`prepare` with the verified replay, target, and triggering commit; a minimal
`build-identity.json` is embedded before freezing. The spec exports only names
from PyInstaller's documented Analysis lists. `collect` inspects the actual
collected tree and recursively lists the executable's Python archives with the
pinned archive viewer. Bootstrap modules in CArchive, PYZ modules, and embedded
scripts are recorded separately; a script name cannot satisfy a required Python
module. It records these identities separately from native
libraries, resources, metadata, archive members, and notices. macOS framework
links remain relative links bounded to the bundle, rather than duplicate files
with invented content hashes. Windows DLL hashes must match verified archive members and the staging
record; packaging selects only these DLLs, preserving unrelated local files. Third-party notices must match the source notices.

Before promotion, index-wheel observations must match hashes from the same
reviewed-input parser used by replay. Source-wheel filenames/hashes are checked
against replay files and native OS/SDK/tool observations are queried again.
The allowlisted existing pip-report reader also checks displayed wheel filenames
and origins. Missing or stale observations fail rather than become public claims.

The target-specific `*-build-components.json` includes packaged version, exact
commit, Python/target, reviewed input hashes, resolved environment distributions,
source/index wheel identities (including the gleplot index wheel), and observed
native tools.
The installed environment includes build dependencies; its distribution list
alone is not evidence that those packages are bundled. Analysis module names and
the collected file inventory describe inclusion. System APIs, drivers, and system
frameworks remain external. This is a bounded component record, not a complete
licence or system-library provenance scanner. Public fields are allowlisted; raw
pip reports, local origins, environment/configuration, and host TOCs stay private.
Preparation, collection, and finalization share a fixed field projection, so
unknown nested metadata in intermediate JSON cannot become a public record.
Build-tool role names refer to the resolved distribution versions without
maintaining a second version list.

After DMG/EXE assembly, `finalize` rechecks bundle bytes and inspects the actual
final payload on its native platform. macOS mounts the DMG read-only, compares
its application tree, checks the generated background and Applications system
link, and detaches with checked exit status. Windows runs the existing installer
silently into a fresh external temporary directory, checks its application tree
and separate icon, and runs its uninstaller with checked exit status. Setup tasks,
application closing/restarting, reboot, and app launch are disabled for this
inspection. Generated uninstaller files are distinguished from bundled app files.
These bounded inspections establish packaging lineage; they do not run a
scientific analysis or certify the delivered workflow.

The finalizer then writes
`<target>-artifact.json` with the actual artifact basename, size, and SHA256,
linked by hash to the build/component record. Windows records also include the
verified Inno engine and compiler hashes. `<target>-SHA256SUMS` is derived from
that final record. The embedded identity has no installer hash; the final
sidecar has no self-hash, avoiding circular digests. Preview artifact labels may
include the preview suffix while the embedded package version stays unchanged.

Recheck downloaded release/rehearsal assets against the triggering checkout:

```bash
python3 -I tools/release_artifacts.py verify --target windows-x64 --commit <expected-commit> --directory <download-directory>
python3 -I tools/release_artifacts.py verify --target macos-arm64 --commit <expected-commit> --directory <download-directory>
```

The expected version/target/Python/input hashes come from that checkout, not the
manifest's assertions. Missing, swapped, stale, or corrupted records/binaries
fail. A read-only job runs this verifier for both dispatch and tag events;
tag publication waits for it, full validation, and both builds. The publishing
job rechecks its separate download with the same verifier, then selects only the
two binaries and their six public sidecars. Replay observations remain separate
Actions evidence. Retention and non-publishing dispatch behaviour are unchanged.
Save all required native records/logs/artifacts before expiry.

Checksums establish byte identity and traceability, not signatures or byte-identical
rebuilds. Startup/import smoke and component inventories do not certify delivered
load/reduce/fit/export/project workflows, nor do they certify every scientific model,
instrument default, optional runtime, or platform. The Python library's flexible
dependency ranges and minimum Python version remain independent of the desktop build
interpreter selected in `packaging/release/tools.json`; the desktop build reproduces
its reviewed dependency wheels and selected gleplot release, while hosted OS tools and
native packaging timestamps can still vary between builds. See the pinned
[PyInstaller spec and archive documentation](https://pyinstaller.org/en/v6.16.0/spec-files.html).

## Bounded scientific diagnostic

The desktop entry accepts `--scientific-acceptance` before ordinary startup.
It requires `--acceptance-inputs`, `--acceptance-root`, `--acceptance-identity`
(JSON), and `--acceptance-token`. The root must be new. This explicit diagnostic
bypasses user-directory and installed-entry-point plugin discovery, redirects
both Qt INI settings scopes and the shared application-data owner, and keeps
inputs, caches, preferences, exports, and projects below that root. It does not
change HOME. Normal interactive startup remains a separate smoke check.

Generate the original synthetic containers with the selected desktop dependencies:

```bash
python3 tools/acceptance_fixtures.py <new-input-directory>
python3 -I tools/desktop_acceptance.py --executable <app-launcher> --inputs <input-directory> --identity <build-identity.json> --output <new-report.json>
```

The input writer uses uproot and native pyhdf, separately from the application.
The application copies the two files, checks their declared SHA256 values, and
reads ROOT and actual HDF4 through the production registry. No tests or source
writers are imported in a frozen invocation. It decodes the packaged logo, checks
the existing embedded version/source-commit/target identity, and verifies frozen
scientific import origins within the payload.

Both fixtures contain twenty raw integer-count bins per detector. Explicit groups
1/2 select raw bins 3–18 inclusive with 0.125 µs width and exact t0 0.3125 µs;
format-specific headers encode that same selection. Alpha is 1, background and
deadtime corrections are off, and binning is fixed at factor 1. Counts
F=120(i+1), B=80(i+1) give fraction asymmetry 0.2 (20 percent), with independent
Poisson ratio error `sqrt(4FB/(F+B)^3)`. A free Constant `A_bg`, seeded at 10 percent,
must fit 20 percent within 0.00001 percent; its standard error must match the
known-error weighted mean within relative 0.0001. Array comparisons use absolute
and relative 1e-12. Parsed desktop text-export values use relative 1e-9 for the
writer's ten-significant-digit output.

Each journey also writes a matplotlib figure folder and runs its script in a spawned
process of the delivered application. This checks that the process starts there and
that the matplotlib modules the script imports were packaged.

The saved current project includes source content identity, grouping overrides,
representation recipe, and fit state. Reload prepares the project, verifies the
source, checks its captured identity, recomputes the representation, and checks
both the fraction/percent conversion and reconstructed fitted curve. No storage
schema or scientific computation revision changes are involved.

The parent waits up to 60 seconds, terminates and reaps the owned process tree on
timeout, and requires exit zero plus a fresh matching invocation report. Reports
record stages, fixture hashes, settings, tolerances, numerical results, and import
origins without temporary absolute paths. The actual reduction recipe uses the
existing public numerical projection; declared expectations remain separate.
Failure reports retain bounded, sanitised launcher diagnostics and record cleanup
errors separately from the primary timeout. Raw launcher output stays temporary.
A failed child, missing or stale report,
missing input/resource/reader, numerical mismatch, export failure, or replay failure
cannot pass. The command retains an outcome report even when analysis fails and
cleans its temporary working directory. It removes developer Python/native search
overrides and uses an OS-only PATH; environment cleaning alone does not prove the
checkout is inaccessible.

Final Windows x64 and macOS arm64 acceptance runs on fresh native jobs with no
checkout, build replay, editable application, or scientific driver dependencies.
A source-verification job binds the small transported tools and original inputs
to the exact commit, existing build identity, notices, and source scenario report.
The native driver uses an isolated standard-library interpreter. The actual child
uses only OS runtime search paths and verifies resolved scientific imports inside
the installed application or mounted bundle, including macOS resource symlinks.

Both native jobs reuse the final-payload inspection lifecycle: silent unattended
Windows installation and checked uninstall, or read-only DMG mount and checked
detach, including image devices left attached without a mounted volume. The
lifecycle rejects pre-existing same-image attachments and verifies device absence
after cleanup. Install and uninstall commands have 120-second budgets; attach and detach
have 60-second budgets, with owned command trees killed and reaped on timeout.
Windows removal is checked for up to 30 seconds after uninstall. Cleanup runs on
success, scientific failure, and timeout; primary and cleanup failures are retained.

The intact delivered launcher and an intact disposable copy must complete both
formats and match the source numerical results. Three disposable, link-preserving
payload copies each omit an
actual required component: the decoded logo, the HDF4 native library, and the
native HDF4 reader backend. Each altered launcher must fail nonzero at the expected
scientific stage with matching identity and invocation. Only the native-library
omission may instead use a component-specific native-loader diagnostic before a
report can be written. Manifest rejection alone cannot satisfy an omission. Timeouts do
not count as successful omission detection. Original media and payload inventories
must remain unchanged, and all disposable copies must be removed.

Both native scientific outcomes are required publication ancestors and execute on
manual dispatch; the publisher remains excluded from dispatch. Separate one-day
Actions artifacts retain the bounded original inputs and explicit scientific JSON
reports, including partial source reports when preparation fails. Failed source
proof remains ineligible for native acceptance. They do not extend the fixed public artifact manifests or release assets,
and raw launcher logs are not uploaded. The independent Linux core-wheel gate and
all replay, component, payload, download, full-validation, and version gates remain
required. This diagnostic is a wiring anchor, not instrument, correction,
uncertainty-coverage, or full numerical certification.

## Guidelines for agents

Agents maintain the changelog and propose releases; they never cut one
unprompted.

- **Keep `[Unreleased]` current.** Every PR with user-visible changes adds
  its entries under `## [Unreleased]` in Keep-a-Changelog sections
  (`### Added` / `### Changed` / `### Fixed` / `### Removed`). Never edit the
  notes of an already-released version, and never remove or duplicate the
  `## [Unreleased]` heading — `tools/release_prep.py` and the release guard
  depend on this structure.
- **When to propose a release.** At the end of a task whose PR has merged,
  check `[Unreleased]`. Propose a release when it holds at least one
  user-visible entry **and** no feature series is mid-flight (do not propose
  between parts of a themed PR run; propose when the series completes).
  Internal-only work — CI, tests, refactors, docs infrastructure — does not
  warrant a release on its own.
- **How to propose.** State the suggested version, the bump kind, and a
  one-line rationale drawn from `[Unreleased]`, then ask for confirmation.
  For example: "`[Unreleased]` now carries the grouping-editor rebuild and
  three fixes — suggest releasing **0.6.0** (minor). Cut it?"
  Also report the size of the test suite: the passed cases and running time summed
  over the six test shards of the latest green `main` run, against the run for the
  previous release. Runner speed varies, so check a large change in time on a second run.
- **Bump rules** (pre-1.0 semver):
  - `minor` — any new user-visible feature, model, panel, or behaviour
    change, and any breaking change to the `.asymp` schema or core API
    (call the break out in the proposal).
  - `patch` — only fixes and small polish; nothing new.
  - `major` — reserved for 1.0.
- **Only after explicit confirmation**, dispatch the workflow with
  `gh workflow run cut-release.yml -f bump=<kind>`. Do not push version
  bumps, changelog rolls, or tags by hand — the workflow is the single path,
  so every release gets the same validation.
- **If the dispatch fails**, read the run log: a missing/expired
  `RELEASE_TOKEN` needs the maintainer to rotate the token (see below); a
  red or pending `CI success` means wait or fix `main` first; a push race
  (someone merged mid-run) is fixed by simply re-running the workflow.

## Permanent project compatibility

A project or wizard cache written by any release remains loadable, including
alpha releases. Keep versioned persistence converters and their released-shape
regression fixtures permanently. A stable format at v1.0 does not remove that
obligation.

Remove obsolete runtime compatibility branches once their conversion is owned
by the persistence boundary and every producer emits the canonical form. Runtime
fitting and editors consume canonical parameters; they do not repair stored
legacy names. A format-only move must preserve numerical meaning, unavailable
models, draft forms, and captured execution history without stamping it current.

## Operational notes

- **`RELEASE_TOKEN`** is a fine-grained PAT owned by the repo admin, scoped
  to this repository only, with **Contents: read and write**. It exists
  because `main` is protected (PRs + `CI success` required) and the admin
  role is the ruleset's bypass actor: a push authenticated by this token may
  land the release commit directly, and — unlike the default
  `GITHUB_TOKEN` — its tag push triggers the downstream tag workflows.
  Rotate it at Settings → Developer settings → Fine-grained tokens, then
  update the `RELEASE_TOKEN` Actions secret.
- **Release cadence** is a judgment call, not a schedule: with builds and
  publishing automated, releasing whenever a coherent user-visible unit has
  landed is cheap and keeps the newest download fresh. GitHub imposes no
  limit on the number of releases (limits are per-release: 1,000 assets,
  2 GiB per file — far above the two installers shipped here).
- **Fixing a bad release**: if the guard in `release.yml` fails after a
  manual tag, delete the tag, fix the tree, and re-tag — or just use the
  Cut release workflow, which cannot produce that mismatch.
