AI-agent workflow
=================

An AI coding agent can drive a complete preliminary μSR analysis through the
packaged ``asymmetry-analysis`` skill on top of the :doc:`asymmetry
command-line interface <cli>`. Claude Code and Codex are the tested hosts.
The skill supplies analysis decision rules and a reporting template; the
underlying subcommands (:doc:`cli`) call the same :mod:`asymmetry.core.workflow`
operations available to Python scripts (:doc:`cookbook`).

Scope
-----

**In scope**: preliminary forward–backward asymmetry analysis of zero-field
(ZF), transverse-field (TF) and longitudinal-field (LF) runs — a temperature
scan or a field scan at one geometry, named or numbered periods in a
multi-period run, Fourier spectra, integral-asymmetry ALC/QLCR field scans,
and a simultaneous group of runs with shared fitted parameters. Input may be
ISIS NeXus (``.nxs``) or PSI (``.bin``, ``.mdu``), using one forward group
against one backward group. "Preliminary" is the operative word: the workflow produces a
defensible first pass — the right model family, a trend, and flagged runs —
not a publication analysis.

**Out of scope.** The workflow does not improvise around any of these; the
skill tells an agent to say so and stop rather than force a fit:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Case
     - Why it is out of scope
   * - Count-domain fitting
     - ``reduce`` only produces asymmetry, not per-detector counts with an
       N₀ and relaxation term.
   * - Multi-group / orientation-resolved analysis
     - The workflow reduces exactly one forward/backward detector pair — the
       file's own, or one named with ``--pair`` — not several groups fit
       together.
   * - Maximum-entropy spectra
     - ``fourier`` provides an FFT and peak table, not maximum entropy
       reconstruction.
   * - Negative-muon (μ⁻) elemental and capture-lifetime analysis
     - Muonic X-ray/gamma elemental spectra are not asymmetry data, and
       Asymmetry's experimental μ⁻ decay-electron capture-lifetime module
       (:doc:`negative_muon_analysis`) is Python-API-only with no CLI
       subcommand or GUI panel.
   * - Rotating-reference-frame runs
     - Data modulated at a reference frequency needs a different demodulation
       step than forward–backward asymmetry. (An RF-resonance *field scan* is
       in scope: ``integral-scan --period green-red`` builds it, though the
       packaged skill does not yet steer an agent to it.)
   * - A fragment of a published multi-field campaign
     - No self-contained scan in the survey and fields the files do not
       record cannot be reconstructed from what is on disk. Two complete
       scans at two recorded fields are analysable even with a gap in run
       numbers between them.

A folder the tool can *load* is not automatically a folder the tool can
*analyse* — loadability is not scope.


.. _agent-skill-installation:

Installing the skill
--------------------

First install the CLI package (``pipx install "asymmetry[agent]"`` or inside
an existing virtual environment — see :doc:`cli` for format extras and
source installs).

Install the skill for an agent, then verify it:

.. code-block:: bash

   asymmetry skill install --agent claude   # or --agent codex
   asymmetry skill check
   asymmetry skill uninstall --agent claude

For developing the skill itself, ``skill install --link`` symlinks the packaged
skill instead of copying it, so edits in a checkout reach the agent without
reinstalling:

.. code-block:: bash

   asymmetry skill install --agent claude --link

A linked install writes no manifest — nothing is written into the package
directory — and needs none: the symlink resolves to the packaged skill, which is
both the proof this command made it (so ``install`` may replace it and
``uninstall`` may remove it, the link only, never what it points at) and the
reason it is always current. ``skill check`` reports it as ``linked
(development)``. A symlink pointing anywhere else is refused without ``--force``.

``skill install`` copies the packaged skill into the agent's usual skill
directory — ``~/.claude/skills/asymmetry-analysis/`` for Claude, or
``~/.agents/skills/asymmetry-analysis/`` for Codex — and stamps a
``.asymmetry-skill.json`` manifest beside ``SKILL.md`` recording the
installed version, so a later ``skill check`` can tell a stale copy from a
current one and ``uninstall`` can tell a directory this command wrote from
one that just happens to be in the way. Pass ``--project`` to install under
``./.claude`` or ``./.agents`` in the current directory instead of the home
directory, or ``--into DIR`` to install (or remove) at an explicit path.
``skill check`` reports, for every installed agent, whether the CLI is on
``PATH``, matplotlib imports, at least one file-format loader extra is
present, and whether each installed skill's manifest matches the running
``asymmetry`` version — rerun ``skill install`` after upgrading the package
if it does not.

**Restart the agent** (or start a new session) after installing or upgrading
the skill — an already-running agent has already scanned its skills
directory and will not pick up a change made mid-session.


The skill
---------

The packaged ``asymmetry-analysis`` skill tells an agent to work through
seven steps: survey the folder; decide alpha (and never guess it); reduce the
scan; confirm the geometry of every non-zero-field scan from the survey's
measured precession and the reduced spectrum rather than the file's stamp;
screen one run with the
wizard; fit the scan as a chained series; read the trend; then write the
summary. Alongside the steps, it carries the decision rules an analyst
applies — which model family the physics calls for versus what AICc ranks
highest, what every fitted amplitude physically means, what to do when many
runs are flagged — and a cost table so an agent screens one or two runs
rather than the whole scan.

The summary template has fixed headings — Experiment, Calibration, Model,
Results, Excluded or flagged runs, What this suggests, Files — and one
governing rule: **every number in the summary must come from a command's
output.** A temperature, field, frequency, rate, exponent, run number, alpha,
χ² or count that no command printed does not go in; a textbook or literature
value may be discussed if it is clearly attributed as such, never presented
as a result of the session.

Reports retain the printed coordinates and ranges of onsets, extrema and
plateaus explicitly in prose. For long scans the decisive points belong in
the report and full tables remain in the named CLI products. Local resonance
comparisons distinguish a resolved narrow component from broad curvature
with an unconstrained width; they also explain why one whole-scan polynomial
baseline was inadequate. A failed observable is kept separate from a precise
parameter beside an unconstrained nuisance term. Final copy checks apply to
all characters, including Markdown punctuation: any cleanup happens in the
saved report before its final audit.

Reports separate an observation, a supported candidate mechanism, and the
quantities that have not been measured. A missing microscopic model limits
parameter extraction and site assignment; it need not prevent a qualitative
explanation supported by the observed change and experimental context. That
explanation belongs in the conclusion with its alternatives and limitations.
Rejected fitted quantities cannot supply such evidence, while poor whole-fit
quality does not automatically erase an independently supported pattern.

Every comparative sentence is checked against its two labelled fit rows,
including the direction of a centre shift and width change. Separate features
can move in opposite directions; a correct table does not correct reversed
prose. Supported qualitative mechanisms remain distinct from unavailable
microscopic fits: narrowing can be consistent with reorientation averaging
hyperfine anisotropy without measuring a coupling or motion rate. File lists
use complete plain paths, one per line, and are finished before the final audit
so their last line is copied as exactly as the scientific results.

Anyone evaluating an agent against this skill — checking that it makes
sensible choices on real data — should start with the rubrics and runner
under ``tools/agent_eval/``: ``tools/agent_eval/rubrics/<dataset>.md`` records
the expected findings for a dataset, and ``tools/agent_eval/run_eval.py``
drives an agent against a copied dataset folder and reports the transcript
and work directory for scoring against the rubric.

The evaluation target is host-specific: use Sonnet through Claude Code and
``gpt-6-luna`` through Codex. Record both the host and exact model with each
result so the two evaluation tracks remain comparable without being conflated.
The Codex runner's image-review turn writes and audits the complete final
report after inspecting the attached plots. ``cost.json`` records
``final_report_audited`` by comparing the reply with the last passed audit;
an audited earlier draft does not verify a rewritten final reply. The runner
preserves the final message's whitespace without trimming or adding a newline,
and its audit comparison is exact. Passed audits likewise print the saved
report unchanged between their markers. Nominated review images are copied
into ``review-images/`` outside the agent project before the second turn;
``image-inputs.json`` records their snapshot paths and hashes. Later replots
cannot replace the pixels supplied for review.
Both turns explicitly request the workspace-write approval mode; the resume
invocation must not fall back to a read-only sandbox.


The number-verification and reply-preparation rules are enforced by
``asymmetry audit`` (see :ref:`cli-audit` in :doc:`cli`).

.. _agent-workflow-limits:

Limits and what is not there yet
----------------------------------

- No headless ``.asymp`` project export — the workflow produces reduced
  data, recipes, series and plots in the work directory, not a project file
  the desktop application can reopen.
- No maximum-entropy transform; ``fourier`` is an FFT.
- No negative-muon (μ⁻) CLI subcommand or GUI panel; the experimental
  capture-lifetime analysis in ``asymmetry.core.negmu``
  (:doc:`negative_muon_analysis`) is Python-API-only.
- No general N-nucleus radical repolarisation model. ``MuRepolarisation``
  seeds and fits a sum of isotropic-muonium terms, one per resolvable
  half-rise; a radical whose repolarisation curve does not decompose that
  way (several coupled nuclei, an anisotropic or solid-state radical) needs
  a model this workflow does not yet have.
- No MCP server. The work directory is the mechanism that gives an agent
  state between separate command invocations in its place.
- Warnings raised inside the fit wizard's worker processes are not collapsed
  by ``_collapse_repeated_warnings`` (which only replaces
  ``warnings.showwarning`` in the parent process), so a ``wizard`` run can
  still print several identical multi-line warning blocks on stderr on
  platforms that spawn worker processes. They are benign noise from seeding
  trial models during the candidate search.

