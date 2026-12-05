"""Generate instrument review prose and diagrams from resolved profile data."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import textwrap
from functools import partial
from pathlib import Path

from asymmetry.core import instruments
from asymmetry.core.instruments.catalog import PROFILES as BUNDLED_PROFILES
from asymmetry.core.instruments.numbering import numbering_template
from asymmetry.core.instruments.resolve import layout_from_profile
from asymmetry.core.instruments.schema import EvidenceStatus, InstrumentProfile
from asymmetry.gui.utils import detector_drawing

if __package__:
    from . import instrument_diagram
else:
    import instrument_diagram

render_profile_diagram = instrument_diagram.render_profile_diagram

PROFILES = {profile.identity.key: profile for profile in BUNDLED_PROFILES}
GENERATED_REVIEW_MARKER = ".. Generated instrument review page; do not edit."
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "docs/_generated/instruments"
MANIFEST_NAME = ".instrument-docs-manifest.json"
_INDEXED_RE = re.compile(r"^(.*?)([1-9]\d*)$")

_STATIC_EVIDENCE_LABELS = {
    "identity": "Identity and beamline",
    "source": "Source",
    "recognition": "Recognition",
    "physical.banks": "Physical banks",
    "physical.elements": "Physical elements",
    "quirks": "File conventions and quirks",
    "defaults": "Defaults",
}
_CATEGORY_HEADINGS = {
    "dimension": ("Dimension", "Dimensions"),
    "acquisition": ("Acquisition", "Acquisitions"),
    "view": ("View", "Views"),
    "readout_set": ("Readout set", "Readout sets"),
    "combined_readout": ("Combined readout", "Combined readouts"),
    "conditional_contribution": ("Conditional contributor", "Conditional contributors"),
    "preset": ("Preset", "Presets"),
}


def _table(headers, rows):
    lines = [".. list-table::", "   :header-rows: 1", "", "   * - " + "\n     - ".join(headers)]
    lines.extend(
        "   * - " + "\n     - ".join(str(value).replace("\n", " ") for value in row) for row in rows
    )
    return "\n".join(lines) + "\n\n"


def _channel_ranges(keys, ordinals):
    numbers = sorted(ordinals[key] for key in keys)
    runs = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return ", ".join(str(run[0]) if len(run) == 1 else f"{run[0]}–{run[-1]}" for run in runs)


def _review_figure(profile, config, uri):
    if config.readout_sets:
        return "".join(
            f"**{readouts.label}**\n\n"
            + _readout_figure(
                profile,
                config,
                uri if index == 0 else uri.removesuffix(".svg") + f"-{readouts.key}.svg",
            )
            for index, readouts in enumerate(config.readout_sets)
        )
    return _readout_figure(profile, config, uri)


def _readout_figure(profile, config, uri):
    text = f".. figure:: {uri}\n   :width: 100%\n   :alt: {profile.identity.name} labelled {config.label} schematic\n\n   {config.label}; numbers identify the recorded histograms.\n\n"
    text += f":download:`Full-size labelled diagram (SVG) <{uri}>`\n\n"
    stem = uri.removesuffix(".svg")
    text += f":download:`Blank numbering diagram (SVG) <{stem}-numbering.svg>` · :download:`Editable numbering table (CSV) <{stem}-numbering.csv>`\n\n"
    text += "Template slot IDs are acquisition/channel identities, independent of view order. Fill in readout labels and histogram numbers; optional physical associations can be unknown or multiple.\n\n"
    conventions = dict.fromkeys(view.convention for view in config.views)
    text += "\n\n".join(conventions) + "\n\n"
    return text


def _detail_table(title, headers, rows):
    return f".. dropdown:: {title}\n\n" + textwrap.indent(_table(headers, rows), "   ") + "\n"


def _split_indexed(text: str) -> tuple[str, int] | None:
    match = _INDEXED_RE.match(text)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def _format_range(prefix: str, start: int, end: int, step: int = 1) -> str:
    span = f"{prefix}{start}–{prefix}{end}"
    return f"{span} (step {step})" if step > 1 else span


def _compact_element_rows(elements):
    """Condense regular numbered bank/layer series into compact range rows."""
    grouped: dict[tuple[str, str], list] = {}
    for element in elements:
        key = (element.bank or "Unknown", element.layer or "Unknown")
        grouped.setdefault(key, []).append(element)
    rows = []
    for (bank, layer), items in grouped.items():
        index = 0
        while index < len(items):
            start_key = _split_indexed(items[index].key)
            start_label = _split_indexed(items[index].label)
            if start_key is not None and start_label is not None and index + 2 < len(items):
                next_key = _split_indexed(items[index + 1].key)
                next_label = _split_indexed(items[index + 1].label)
                if (
                    next_key is not None
                    and next_label is not None
                    and next_key[0] == start_key[0]
                    and next_label[0] == start_label[0]
                ):
                    step = next_key[1] - start_key[1]
                    if step > 0 and next_label[1] - start_label[1] == step:
                        end = index + 1
                        while end + 1 < len(items):
                            cand_key = _split_indexed(items[end + 1].key)
                            cand_label = _split_indexed(items[end + 1].label)
                            offset = (end + 1 - index) * step
                            if cand_key == (start_key[0], start_key[1] + offset) and cand_label == (
                                start_label[0],
                                start_label[1] + offset,
                            ):
                                end += 1
                            else:
                                break
                        if end - index + 1 >= 3:
                            offset = (end - index) * step
                            rows.append(
                                (
                                    _format_range(
                                        start_key[0], start_key[1], start_key[1] + offset, step
                                    ),
                                    _format_range(
                                        start_label[0],
                                        start_label[1],
                                        start_label[1] + offset,
                                        step,
                                    ),
                                    bank,
                                    layer,
                                )
                            )
                            index = end + 1
                            continue
            element = items[index]
            rows.append((element.key, element.label, bank, layer))
            index += 1
    return rows


def _single_indexed(values: tuple[str, ...]) -> tuple[str, int] | None:
    if len(values) != 1:
        return None
    return _split_indexed(values[0])


def _compact_channel_rows(channels, element_banks: dict[str, str | None]):
    """Condense contiguous bank-aligned channel runs while CSV exports stay per-channel."""
    rows = []
    index = 0
    while index < len(channels):
        first = channels[index]
        first_key = _split_indexed(first.key)
        first_phys = _single_indexed(first.physical)
        first_label = _single_indexed(first.file_labels)
        first_bank = element_banks.get(first.physical[0]) if len(first.physical) == 1 else None
        can_run = (
            first_key is not None
            and (not first.physical or first_phys is not None)
            and (not first.file_labels or first_label is not None)
        )
        end = index
        if can_run:
            while end + 1 < len(channels):
                cand = channels[end + 1]
                offset = end + 1 - index
                cand_bank = element_banks.get(cand.physical[0]) if len(cand.physical) == 1 else None
                phys_ok = (not first.physical and not cand.physical) or (
                    first_phys is not None
                    and _single_indexed(cand.physical) == (first_phys[0], first_phys[1] + offset)
                )
                label_ok = (not first.file_labels and not cand.file_labels) or (
                    first_label is not None
                    and _single_indexed(cand.file_labels)
                    == (first_label[0], first_label[1] + offset)
                )
                if (
                    cand.ordinal == first.ordinal + offset
                    and cand.relationship == first.relationship
                    and cand_bank == first_bank
                    and _split_indexed(cand.key) == (first_key[0], first_key[1] + offset)
                    and phys_ok
                    and label_ok
                ):
                    end += 1
                else:
                    break
        if end - index + 1 >= 3:
            last = channels[end]
            offset = end - index
            rows.append(
                (
                    _format_range(first_key[0], first_key[1], first_key[1] + offset),
                    f"{first.ordinal}–{last.ordinal}",
                    _format_range(first_phys[0], first_phys[1], first_phys[1] + offset)
                    if first_phys is not None
                    else "Unknown",
                    _format_range(first_label[0], first_label[1], first_label[1] + offset)
                    if first_label is not None
                    else "Unverified",
                    first.relationship or "No additional relationship asserted",
                )
            )
            index = end + 1
        else:
            rows.append(
                (
                    first.key,
                    first.ordinal,
                    ", ".join(first.physical) or "Unknown",
                    ", ".join(first.file_labels) or "Unverified",
                    first.relationship or "No additional relationship asserted",
                )
            )
            index += 1
    return rows


def _fact_descriptions(profile: InstrumentProfile) -> dict[str, tuple[str, str, str | None]]:
    """Map every declared profile fact key directly from owning objects without dot splitting."""
    table: dict[str, tuple[str, str, str | None]] = {
        key: (key, label, None) for key, label in _STATIC_EVIDENCE_LABELS.items()
    }
    for bank in profile.detectors.banks:
        for dimension in bank.dimensions:
            table[f"dimension.{bank.key}.{dimension.name}"] = (
                "dimension",
                f"{bank.label} — {dimension.name}",
                None,
            )
    configs = {config.key: config for config in profile.detectors.acquisitions}
    for config in profile.detectors.acquisitions:
        table[f"acquisition.{config.key}"] = ("acquisition", config.label, None)
        for view in config.views:
            table[f"view.{config.key}.{view.key}"] = ("view", view.label, config.label)
        for readouts in config.readout_sets:
            table[f"readout_set.{config.key}.{readouts.key}"] = (
                "readout_set",
                readouts.label,
                config.label,
            )
        for road in config.combined_readouts:
            table[f"combined_readout.{config.key}.{road.channel}"] = (
                "combined_readout",
                road.channel,
                config.label,
            )
        for contribution in config.conditional_contributions:
            table[f"conditional_contribution.{config.key}.{contribution.channel}"] = (
                "conditional_contribution",
                contribution.channel,
                config.label,
            )
    for entry in profile.presets:
        acq_label = configs[entry.acquisition].label
        for preset in entry.presets:
            table[f"preset.{entry.acquisition}.{preset.name}"] = ("preset", preset.name, acq_label)
    return table


def _format_evidence_subject(
    category: str, entries: list[tuple[str, str | None]], total_acquisitions: int
) -> str:
    if category in _STATIC_EVIDENCE_LABELS:
        return entries[0][0]
    singular, plural = _CATEGORY_HEADINGS[category]
    heading = singular if len(entries) == 1 else plural
    if total_acquisitions <= 1 or all(acq is None for _, acq in entries):
        return f"{heading}: {', '.join(dict.fromkeys(item for item, _ in entries))}"
    by_item: dict[str, list[str]] = {}
    for item, acq in entries:
        assert acq is not None
        by_item.setdefault(item, []).append(acq)
    all_acquisitions = {acq for _, acq in entries if acq is not None}
    if len(all_acquisitions) == 1:
        only_acq = next(iter(all_acquisitions))
        return f"{heading}: {', '.join(by_item)} ({only_acq})"
    if all(len(acqs) == total_acquisitions for acqs in by_item.values()):
        return f"{heading}: {', '.join(by_item)} (all acquisitions)"
    parts = [
        f"{item} ({'all acquisitions' if len(acqs) == total_acquisitions else ', '.join(acqs)})"
        for item, acqs in by_item.items()
    ]
    return f"{heading}: {'; '.join(parts)}"


def _evidence_rows(profile: InstrumentProfile):
    """Return human-readable evidence rows, merging identical entries per category."""
    descriptions = _fact_descriptions(profile)
    merged: dict[tuple, list[tuple[str, str | None]]] = {}
    for evidence in profile.sources.evidence:
        category, item, acq_label = descriptions[evidence.fact]
        source_text = f"{evidence.reference or 'No independent source'} {evidence.locator}".strip()
        group_key = (category, evidence.status.value, source_text, evidence.detail)
        merged.setdefault(group_key, []).append((item, acq_label))
    total_acquisitions = len(profile.detectors.acquisitions)
    return [
        (
            _format_evidence_subject(category, entries, total_acquisitions),
            status,
            source_text,
            detail,
        )
        for (category, status, source_text, detail), entries in merged.items()
    ]


_ET_AL_RE = re.compile(r"\bet al\.")
_APS_VOLUME_RE = re.compile(r"\b(\d+),\s*(\d+\s*\(\d{4}\))")


def _format_reference(reference) -> str:
    formatted = _ET_AL_RE.sub("*et al.*", reference.title)
    formatted = _APS_VOLUME_RE.sub(r"**\1**, \2", formatted)
    if "*" in formatted:
        return f"* ``{reference.key}``: {formatted} (`source <{reference.url}>`_)."
    return f"* ``{reference.key}``: `{reference.title} <{reference.url}>`_."


def profile_rst(profile: InstrumentProfile, diagrams: dict[str, str]) -> str:
    """Return deterministic reviewer-facing prose without publishing private names."""
    identity, review = profile.identity, profile.review
    title = f"{identity.name} ({identity.facility})"
    status = "Review recorded" if review.reviewed else "No instrument-scientist review recorded"
    text = f"{title}\n{'=' * len(title)}\n\n"
    text += f"Profile ``{identity.key}``, revision ``{identity.revision}``. **{status}.**\n\n{review.scope}\n\n"
    identity_evidence = next(e for e in profile.sources.evidence if e.fact == "identity")
    if identity.beamline:
        beamline_label = (
            f"{identity.beamline} (unverified)"
            if identity_evidence.status is EvidenceStatus.UNVERIFIED
            else identity.beamline
        )
    else:
        beamline_label = "Unknown (unverified)"
    text += f"Beamline: **{beamline_label}**.\n\n"
    if review.reviewed:
        text += f"Reviewer: {review.public_name or 'name withheld'}.\n\n"
    leading = next(iter(profile.detectors.acquisitions), None)
    if leading is not None and leading.key in diagrams:
        text += _review_figure(profile, leading, diagrams[leading.key])
    assumptions = tuple(
        dict.fromkeys(
            (evidence.status.value, evidence.detail)
            for evidence in profile.sources.evidence
            if evidence.fact.startswith(("acquisition.", "preset."))
            and evidence.status.value in {"Unverified", "Asymmetry-defined"}
        )
    )
    if assumptions:
        text += (
            "Key assumptions\n---------------\n\n"
            + "\n".join(f"* **{status}:** {detail}" for status, detail in assumptions)
            + "\n\n"
        )
    text += f"Source\n------\n\nDeclared family: **{profile.source.kind}**. {profile.source.description}\n\n"
    text += "Source declarations do not replace recorded timing, grouping, correction, or calibration settings.\n\n"
    text += "Recognition\n-----------\n\n"
    text += _table(
        ("Evidence kind", "Declared names", "Matching"),
        (
            ("Metadata", ", ".join(profile.recognition.aliases) or "None", "Compact substring"),
            (
                "Filename",
                ", ".join(profile.recognition.filename_tokens) or "None",
                "Basename token boundaries; run digits may follow",
            ),
        ),
    )
    text += "Facility precedence and acquired-channel checks remain authoritative; an ambiguous name alone does not certify an instrument.\n\n"
    text += "Physical structure\n------------------\n\n"
    text += (
        _table(
            ("Bank key", "Name", "Structure"),
            ((bank.key, bank.label, bank.description) for bank in profile.detectors.banks),
        )
        if profile.detectors.banks
        else "Physical bank structure is unknown.\n\n"
    )
    if profile.detectors.elements:
        text += _detail_table(
            "Detailed physical elements and affiliations",
            ("Physical key", "Label", "Bank", "Layer"),
            _compact_element_rows(profile.detectors.elements),
        )
    dimensions = [
        (bank.key, dimension.name, dimension.value, dimension.units)
        for bank in profile.detectors.banks
        for dimension in bank.dimensions
    ]
    text += (
        _table(("Bank", "Physical annotation", "Value", "Units"), dimensions)
        if dimensions
        else "No numerical physical dimensions are declared. Schematic distances are not detector dimensions or acceptance weights.\n\n"
    )
    if not profile.detectors.acquisitions:
        text += "Acquisition and geometry\n------------------------\n\nNo acquisition map or geometry is declared. A preset-free generic schematic requires the actual acquired histogram count.\n\n"
    element_banks = {element.key: element.bank for element in profile.detectors.elements}
    for config in profile.detectors.acquisitions:
        heading = f"Acquisition: {config.label}"
        text += f"{heading}\n{'-' * len(heading)}\n\nConfiguration key: ``{config.key}``. Histogram numbers identify the recorded channels; geometry does not redefine them. Shared hardware affiliations do not establish an exact count equation or statistical independence.\n\n"
        layout = layout_from_profile(profile, config.key)
        text += f"Legacy layout key: ``{layout.name}``; displayed instrument: **{layout.display_name or layout.name}**.\n\n"
        if config.readout_sets:
            text += _table(
                ("Readout set", "Acquired channels", "Default preset"),
                ((r.label, ", ".join(r.channels), r.default_preset) for r in config.readout_sets),
            )
            text += "These are alternative analysis selections, not count equations or independent copies of shared events.\n\n"
        if config.combined_readouts:
            text += _table(
                ("Combined channel", "Known constituents"),
                ((r.channel, ", ".join(r.constituents)) for r in config.combined_readouts),
            )
        if config.conditional_contributions:
            text += _table(
                ("Conditional contributor", "Possible destinations"),
                ((r.channel, ", ".join(r.destinations)) for r in config.conditional_contributions),
            )
            text += "An unresolved contributor conflicts with either possible combined destination when selected together; no port is inferred.\n\n"
        if config.reference_arrows:
            text += _table(
                ("Schematic direction cue", "Start", "End"),
                ((arrow.label, arrow.start, arrow.end) for arrow in config.reference_arrows),
            )
            text += "Direction cues are schematic declarations, not measured run-specific field or spin settings.\n\n"
        if config.key in diagrams and config is not leading:
            text += _review_figure(profile, config, diagrams[config.key])
        text += _table(
            ("View", "Coordinate status", "Units", "Viewing convention"),
            ((view.label, view.scale, view.units, view.convention) for view in config.views),
        )
        if config.beam is not None:
            text += f"Beam direction in the common arrangement frame: ``{config.beam.vector}``.\n\n"
            beam_rows = []
            for view, bank in zip(config.views, layout.banks, strict=True):
                orientation, beam = view.orientation, bank.beam
                beam_rows.append(
                    (
                        view.label,
                        orientation.right if orientation else "Unknown",
                        orientation.up if orientation else "Unknown",
                        orientation.toward
                        if orientation and orientation.toward is not None
                        else "Unknown",
                        beam.screen if beam else "Unknown",
                        beam.toward if beam and beam.toward is not None else "Unknown",
                    )
                )
            text += _table(
                (
                    "View",
                    "Screen right",
                    "Screen up",
                    "Toward viewer",
                    "Beam screen components",
                    "Beam toward component",
                ),
                beam_rows,
            )
            text += "Toward components are positive out of the screen and negative into it. Unknown viewing sense remains unknown. Basis vectors describe the declared arrangement frame, independently of view-local detector placements.\n\n"
        entry = next(entry for entry in profile.presets if entry.acquisition == config.key)
        ordinals = {channel.key: channel.ordinal for channel in config.channels}
        if not entry.presets:
            text += "No scientific grouping preset is declared for this configuration.\n\n"
        for index, preset in enumerate(entry.presets):
            text += f"**{preset.name}{' (default)' if index == 0 else ''}**\n\n"
            text += _table(
                ("Group", "Name", "Histograms"),
                (
                    (group.id, group.name, _channel_ranges(group.channels, ordinals))
                    for group in preset.groups
                ),
            )
            text += f"Positive/forward leg: group {preset.forward_group}; negative/backward leg: group {preset.backward_group}. The scalar balance remains experiment-specific.\n\n"
            if preset.projections:
                text += _table(
                    (
                        "Projection",
                        "Positive/forward leg",
                        "Negative/backward leg",
                        "Default alpha",
                    ),
                    (
                        (
                            projection.label,
                            projection.forward_group,
                            projection.backward_group,
                            projection.alpha,
                        )
                        for projection in preset.projections
                    ),
                )
                text += "Projection labels and initial balances do not certify calibrated physical vector components. Overlap across separate projections is intentional.\n\n"
        text += _detail_table(
            "Detailed histogram map",
            (
                "Channel key",
                "Histogram number",
                "Physical affiliation",
                "Expected file labels",
                "Relationship limits",
            ),
            _compact_channel_rows(config.channels, element_banks),
        )
    text += "File conventions and defaults\n-----------------------------\n\n"
    text += (
        "\n".join(f"* {quirk}" for quirk in profile.quirks) + "\n\n"
        if profile.quirks
        else "No instrument-specific file quirk is declared.\n\n"
    )
    text += f"Unconditional default-preset application on fresh load: **{'yes' if profile.defaults.apply_default_preset_on_load else 'no'}**. This definition supplies display and explicit preset data; it does not apply revised defaults to recorded analyses.\n\n"
    rule = profile.defaults.absent_file_grouping
    if rule is not None:
        text += (
            f"An absent file grouping table on fresh **{rule.acquisition}** data with "
            f"explicit **{rule.detector_orientation}** detector orientation selects "
            f"the **{rule.preset}** preset. Present file tables and saved requests "
            "retain precedence.\n\n"
        )
    rule = profile.defaults.legacy_v1_zero_grouping
    if rule is not None:
        text += (
            f"Matching single-period NeXus V1 **{rule.acquisition}** data with an "
            f"all-zero grouping table and **{rule.detector_orientation}** detector orientation "
            f"use the **{rule.preset}** preset. See :ref:`legacy-v1-zero-grouping` "
            "for the input conditions and warning.\n\n"
        )
    text += "Evidence and unresolved assumptions\n-----------------------------------\n\n"
    text += "Status applies to the named fact or coherent table, separately from expert review. Unknown affiliations stay unknown even when other rows have source support.\n\n"
    text += _table(
        ("Fact or table", "Evidence status", "Source and locator", "Scope and limits"),
        _evidence_rows(profile),
    )
    text += "References\n----------\n\n"
    text += (
        "\n".join(_format_reference(reference) for reference in profile.sources.references)
        or "No independent primary reference is recorded."
    )
    return text + "\n"


def generate_profile(
    profile: InstrumentProfile, directory: Path, *, image_prefix: str = ""
) -> Path:
    """Write a deterministic reviewer artifact for every declared acquisition."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = profile.identity.key.replace(".", "_")
    diagrams = {}
    for config in profile.detectors.acquisitions:
        for index, readouts in enumerate(config.readout_sets or (None,)):
            suffix = f"-{readouts.key}" if index else ""
            name = f"{stem}-{config.key}{suffix}.svg"
            key = readouts.key if readouts else None
            slots = numbering_template(profile, config.key)
            if readouts is not None:
                slots = tuple(slot for slot in slots if slot.channel in readouts.channels)
            for blank in (False, True):
                output = name.replace(".svg", "-numbering.svg") if blank else name
                render_profile_diagram(
                    profile, config.key, directory / output, blank=blank, readout_set=key
                )
            with (directory / name.replace(".svg", "-numbering.csv")).open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    (
                        "Slot ID",
                        "Readout label",
                        "Histogram ordinal",
                        "Physical association / detector label(s), if known",
                    )
                )
                writer.writerows((slot.id, "", "", "") for slot in slots)
            if index == 0:
                diagrams[config.key] = f"{image_prefix}/{name}" if image_prefix else name
    page = directory / f"{stem}.rst"
    page.write_text(profile_rst(profile, diagrams), encoding="utf-8")
    return page


def remove_retired_review_html(app, *, docnames):
    """Remove only HTML corresponding to retired marker-owned source stubs."""
    if app.builder.name != "html":
        return
    for docname in docnames:
        output = Path(app.builder.get_outfilename(docname))
        if not output.resolve().is_relative_to(Path(app.outdir).resolve()):
            raise ValueError(
                "Generated instrument review output must stay inside the build directory"
            )
        output.unlink(missing_ok=True)


def generate_review_pages(app, config):
    """Materialise catalog-owned source stubs before Sphinx discovers documents."""
    if config.instrument_review_directory is None:
        return
    source = Path(app.srcdir).resolve()
    directory = (source / config.instrument_review_directory).resolve()
    if directory == source or not directory.is_relative_to(source):
        raise ValueError(
            "Generated instrument review directory must be inside the source directory"
        )
    wanted = {
        key.replace(".", "_")
        + ".rst": f"{GENERATED_REVIEW_MARKER}\n\n.. instrument-profile:: {key}\n"
        for key in sorted(PROFILES)
    }
    if any(Path(name).name != name or "\\" in name for name in wanted):
        raise ValueError("Generated instrument review pages require local filenames")
    directory.mkdir(parents=True, exist_ok=True)
    if len(wanted) != len(PROFILES):
        raise ValueError("Instrument review profiles require distinct public page names")
    retired = []
    for page in directory.glob("*.rst"):
        if page.is_symlink() or not page.resolve().is_relative_to(directory):
            raise ValueError(
                "Generated instrument review sources must be ordinary files inside their directory"
            )
        owned = page.read_text(encoding="utf-8").startswith(GENERATED_REVIEW_MARKER + "\n")
        if page.name in wanted and not owned:
            raise ValueError(f"Cannot replace authored instrument review source: {page}")
        if owned and page.name not in wanted:
            retired.append(page)
    for page in retired:
        page.unlink()
    for name, text in wanted.items():
        page = directory / name
        if not page.exists() or page.read_text(encoding="utf-8") != text:
            page.write_text(text, encoding="utf-8")
    if retired:
        app.connect(
            "builder-inited",
            partial(
                remove_retired_review_html,
                docnames=tuple(
                    page.relative_to(source).with_suffix("").as_posix() for page in retired
                ),
            ),
        )


def prioritize_review_pages(app, env, docnames):
    """Read generated instrument review pages first so their SVG diagrams exist for callers."""
    configured = app.config.instrument_review_directory
    if configured is None:
        return
    source = Path(app.srcdir).resolve()
    directory = (source / configured).resolve()
    if directory == source or not directory.is_relative_to(source):
        return
    prefix = directory.relative_to(source).as_posix() + "/"
    docnames.sort(key=lambda name: not name.startswith(prefix))


def setup(app):
    from docutils import nodes
    from docutils.parsers.rst import Directive
    from docutils.statemachine import StringList
    from sphinx.util.nodes import nested_parse_with_titles

    class InstrumentProfileDirective(Directive):
        required_arguments = 1

        def run(self):
            env = self.state.document.settings.env
            for dependency in (
                Path(__file__),
                Path(instrument_diagram.__file__),
                Path(detector_drawing.__file__),
                *Path(instruments.__file__).parent.glob("*.py"),
            ):
                env.note_dependency(str(dependency.resolve()))
            profile = PROFILES[self.arguments[0]]
            directory = Path(env.srcdir) / "_generated" / "instruments"
            page = generate_profile(profile, directory, image_prefix="/_generated/instruments")
            container = nodes.container()
            nested_parse_with_titles(
                self.state, StringList(page.read_text().splitlines(), source=str(page)), container
            )
            return container.children

    app.add_config_value("instrument_review_directory", None, "env", types=(str, type(None)))
    app.connect("config-inited", generate_review_pages)
    app.connect("env-before-read-docs", prioritize_review_pages)
    app.add_directive("instrument-profile", InstrumentProfileDirective)
    return {"parallel_read_safe": False, "parallel_write_safe": True}


def _default_image_prefix(output_dir: Path) -> str:
    return "/_generated/instruments" if output_dir.resolve() == DEFAULT_OUTPUT_DIR.resolve() else ""


def _read_manifest(directory: Path) -> set[str]:
    manifest = directory / MANIFEST_NAME
    if not manifest.is_file():
        return set()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return set(data.get("files", ()))


def _expected_profile_filenames(profile: InstrumentProfile) -> list[str]:
    stem = profile.identity.key.replace(".", "_")
    names = [f"{stem}.rst"]
    for config in profile.detectors.acquisitions:
        for index, readouts in enumerate(config.readout_sets or (None,)):
            suffix = f"-{readouts.key}" if index else ""
            base = f"{stem}-{config.key}{suffix}"
            names.extend((f"{base}.svg", f"{base}-numbering.svg", f"{base}-numbering.csv"))
    return names


def _generate_all(directory: Path, *, image_prefix: str) -> list[Path]:
    previous = _read_manifest(directory)
    pages = [
        generate_profile(PROFILES[key], directory, image_prefix=image_prefix)
        for key in sorted(PROFILES)
    ]
    current = {
        name for key in sorted(PROFILES) for name in _expected_profile_filenames(PROFILES[key])
    }
    for retired in sorted(previous - current):
        (directory / retired).unlink(missing_ok=True)
    (directory / MANIFEST_NAME).write_text(
        json.dumps({"files": sorted(current)}, indent=2) + "\n", encoding="utf-8"
    )
    return pages


def check_generated_directory(
    output_dir: Path, *, image_prefix: str | None = None
) -> tuple[int, list[str]]:
    """Return ``(expected_count, issues)`` comparing manifest-tracked artifacts only."""
    prefix = _default_image_prefix(output_dir) if image_prefix is None else image_prefix
    with tempfile.TemporaryDirectory() as tmp:
        expected_dir = Path(tmp)
        _generate_all(expected_dir, image_prefix=prefix)
        expected_files = {
            path.name: path for path in sorted(expected_dir.iterdir()) if path.name != MANIFEST_NAME
        }
        issues = []
        for name, expected in expected_files.items():
            actual = output_dir / name
            if not actual.is_file() or actual.read_bytes() != expected.read_bytes():
                issues.append(f"stale-or-missing:{name}")
        for retired in sorted(_read_manifest(output_dir) - set(expected_files)):
            if (output_dir / retired).exists():
                issues.append(f"retired:{retired}")
        return len(expected_files), issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--image-prefix",
        default=None,
        help="Optional URI prefix for generated diagrams; defaults to /_generated/instruments for the repo output directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files in --output match current bundled profiles.",
    )
    args = parser.parse_args()
    image_prefix = (
        _default_image_prefix(args.output) if args.image_prefix is None else args.image_prefix
    )
    if args.check:
        count, issues = check_generated_directory(args.output, image_prefix=image_prefix)
        if issues:
            print(
                f"Generated instrument artifact mismatch in {args.output}: " + ", ".join(issues),
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"All {count} generated files in {args.output} match.")
    else:
        for page in _generate_all(args.output, image_prefix=image_prefix):
            print(page)
