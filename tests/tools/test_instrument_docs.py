"""Review output is generated from the same resolved profiles as the real display."""

from dataclasses import replace
from xml.etree import ElementTree

from asymmetry.core.instruments.isis_emu import PROFILE
from tests._instrument_profiles import synthetic_profile, synthetic_profiles
from tools.instrument_docs import generate_profile, profile_rst, render_profile_diagram


def test_emu_review_is_deterministic_and_discloses_scientific_limits(tmp_path):
    first = generate_profile(PROFILE, tmp_path / "first")
    second = generate_profile(PROFILE, tmp_path / "second")
    assert first.read_text() == second.read_text()
    first_svg = first.with_name("isis_emu-nexus96.svg")
    second_svg = second.with_name("isis_emu-nexus96.svg")
    assert first_svg.read_bytes() == second_svg.read_bytes()
    text = first.read_text()
    assert "No instrument-scientist review" in text
    assert "Asymmetry-defined" in text
    assert "not a facility-validated quantitative vector measurement" in text
    assert "normalised concentric radii are drawing choices" in text
    assert "Unverified" in text
    assert "nexus96" in text
    assert "d1–d46 (step 3)" in text
    assert "c1–c48" in text
    assert "c49–c96" in text
    assert "Basename token boundaries; run digits may follow" in text
    assert "Compact substring" in text
    assert "EMU_Manual.pdf" in text
    assert ElementTree.parse(first_svg).getroot().tag.endswith("svg")
    import csv

    with first.with_name("isis_emu-nexus96-numbering.csv").open(newline="") as stream:
        csv_rows = list(csv.reader(stream))
    assert len(csv_rows) == 97


def test_consent_is_required_to_publish_a_recorded_name():
    review = replace(PROFILE.review, reviewed=True, reviewer="Example reviewer", name_consent=False)
    hidden = replace(PROFILE, review=review)
    assert "Example reviewer" not in profile_rst(hidden, {})
    visible = replace(hidden, review=replace(review, name_consent=True))
    assert "Example reviewer" in profile_rst(visible, {})


def test_all_synthetic_configurations_exercise_actual_diagram_and_page_generation(tmp_path):
    for name, profile in synthetic_profiles().items():
        page = generate_profile(profile, tmp_path / name)
        text = page.read_text()
        for config in profile.detectors.acquisitions:
            assert config.key in text
            diagram = page.with_name(f"test_fixture-{config.key}.svg")
            root = ElementTree.parse(diagram).getroot()
            labels = " ".join(root.itertext())
            assert all(view.label in labels for view in config.views)
        if name == "combined_split":
            assert "Unknown" in text
            assert "No count equation or independence" in text


def test_metadata_only_review_does_not_invent_geometry(tmp_path):
    profile = synthetic_profile()
    text = generate_profile(profile, tmp_path).read_text()
    assert "No acquisition map or geometry is declared" in text
    assert list(tmp_path.glob("*.svg")) == []
    generic = tmp_path / "explicitly-generic.svg"
    render_profile_diagram(profile, None, generic, n_histograms=3)
    assert ElementTree.parse(generic).getroot().tag.endswith("svg")


def test_incremental_sphinx_rebuild_tracks_profile_and_generator_sources(tmp_path, monkeypatch):
    import io
    import os
    from pathlib import Path

    from sphinx.application import Sphinx
    from sphinx.util.docutils import docutils_namespace

    from asymmetry.core.instruments import isis_emu
    from tools import instrument_docs

    source = tmp_path / "docs"
    source.mkdir()
    (source / "conf.py").write_text(
        "extensions = ['tools.instrument_docs', 'sphinx_design']\nproject = 'Profile fixture'\n"
    )
    (source / "index.rst").write_text(".. instrument-profile:: isis.emu\n")
    generator = tmp_path / "generator.py"
    generator.write_text("# Initial generator dependency\n")
    monkeypatch.setattr(instrument_docs, "__file__", str(generator))
    output, doctrees = tmp_path / "html", tmp_path / "doctrees"
    with docutils_namespace():
        first = Sphinx(
            str(source),
            str(source),
            str(output),
            str(doctrees),
            "html",
            status=io.StringIO(),
            warning=io.StringIO(),
        )
        first.build()
    assert first.statuscode == 0
    dependencies = {Path(path).resolve() for path in first.env.dependencies["index"]}
    assert Path(isis_emu.__file__).resolve() in dependencies
    assert generator.resolve() in dependencies
    assert Path(instrument_docs.detector_drawing.__file__).resolve() in dependencies
    assert "Changed fixture title" not in (output / "index.html").read_text()
    changed = replace(PROFILE, identity=replace(PROFILE.identity, name="Changed fixture title"))
    monkeypatch.setitem(instrument_docs.PROFILES, PROFILE.identity.key, changed)
    modified = max(generator.stat().st_mtime, first.env.all_docs["index"]) + 2
    os.utime(generator, (modified, modified))
    with docutils_namespace():
        second = Sphinx(
            str(source),
            str(source),
            str(output),
            str(doctrees),
            "html",
            status=io.StringIO(),
            warning=io.StringIO(),
        )
        second.build()
    assert second.statuscode == 0
    assert "Changed fixture title" in (output / "index.html").read_text()


def test_unknown_and_unverified_beamlines_are_explicitly_qualified():
    from asymmetry.core.instruments import ALC, DOLLY, GPD, LEM, LTF

    unknown = synthetic_profile()
    assert unknown.identity.beamline is None
    assert "Beamline: **Unknown (unverified)**." in profile_rst(unknown, {})
    for profile in (ALC, DOLLY, GPD, LEM, LTF):
        assert profile.identity.beamline is not None
        assert f"Beamline: **{profile.identity.beamline} (unverified)**." in profile_rst(
            profile, {}
        )
    assert "Beamline: **EMU beamline (ISIS European Muon Facility)**." in profile_rst(PROFILE, {})


def test_psi_review_preserves_legacy_variants_and_declared_direction_cues(tmp_path):
    from asymmetry.core.instruments import FLAME, GPS, HAL9500

    gps = generate_profile(GPS, tmp_path / "gps").read_text()
    assert "Legacy layout key: ``GPS-RD``; displayed instrument: **GPS**" in gps
    assert "Legacy layout key: ``GPS-RD15``; displayed instrument: **GPS**" in gps
    assert "not an exact count equation or independence claim" in gps
    assert "initial projection balances" in gps
    flame = generate_profile(FLAME, tmp_path / "flame")
    text = flame.read_text()
    assert "Beam direction in the common arrangement frame" in text
    assert "Blank numbering diagram" in text
    assert "Editable numbering table" in text
    svg = flame.with_name("psi_flame-eight_channel.svg")
    labels = " ".join(ElementTree.parse(svg).getroot().itertext())
    assert "Beam" in labels
    assert "initial muon spin" not in labels
    assert "main magnetic field" not in labels
    assert "HIFI, HAL9500" in profile_rst(HAL9500, {})
    assert "HAL" in profile_rst(HAL9500, {})


def test_shared_psi_assumptions_are_summarised_once_with_human_readable_evidence():
    from asymmetry.core.instruments import GPS
    from asymmetry.core.instruments.schema import EvidenceStatus

    text = profile_rst(GPS, {})
    summary = text.split("Key assumptions\n", 1)[1].split("\nSource\n", 1)[0]
    acquisition_detail = "Preserved ordinal/label map; combined/split roads"
    wep_detail = "Explicit WEP compatibility projections"
    assert summary.count(acquisition_detail) == 1
    assert summary.count(wep_detail) == 1
    assert text.count(acquisition_detail) == 2
    assert text.count(wep_detail) == 2
    assert "preset.root_combined_split.Longitudinal" not in text
    assert "Presets: Longitudinal (all acquisitions)" in text
    assert "Rev. Sci. Instrum. **88**, 093301 (2017)" in text
    evidence = tuple(
        replace(item, status=EvidenceStatus.AUTHORED)
        if item.fact == "acquisition.bin_combined"
        else item
        for item in GPS.sources.evidence
    )
    qualified = replace(GPS, sources=replace(GPS.sources, evidence=evidence))
    summary = profile_rst(qualified, {}).split("Key assumptions\n", 1)[1].split("\nSource\n", 1)[0]
    assert summary.count(acquisition_detail) == 2


def test_generated_svgs_include_preset_colour_legends_and_active_context_distinction(tmp_path):
    from asymmetry.core.instruments import GPS, HAL9500
    from asymmetry.core.instruments.isis_musr import PROFILE as MUSR

    emu_page = generate_profile(PROFILE, tmp_path / "emu")
    emu_svg = emu_page.with_name("isis_emu-nexus96.svg")
    emu_text = " ".join(ElementTree.parse(emu_svg).getroot().itertext())
    assert "Longitudinal preset" in emu_text
    assert "Forward" in emu_text
    assert "Backward" in emu_text

    musr_page = generate_profile(MUSR, tmp_path / "musr")
    musr_svg = musr_page.with_name("isis_musr-nexus64.svg")
    musr_text = " ".join(ElementTree.parse(musr_svg).getroot().itertext())
    assert "Longitudinal preset" in musr_text
    assert musr_text.index("Backward") < musr_text.index("Forward")

    gps_page = generate_profile(GPS, tmp_path / "gps")
    gps_svg = gps_page.with_name("psi_gps-bin_combined.svg")
    gps_raw = gps_svg.read_text(encoding="utf-8")
    gps_text = " ".join(ElementTree.parse(gps_svg).getroot().itertext())
    assert "Ungrouped (active)" in gps_text
    assert "Repeated context (read-only)" in gps_text
    assert "stroke-dasharray" in gps_raw
    assert "#e2e5ea" in gps_raw
    assert "#ffffff" in gps_raw

    gps_blank_svg = gps_page.with_name("psi_gps-bin_combined-numbering.svg")
    gps_blank_text = " ".join(ElementTree.parse(gps_blank_svg).getroot().itertext())
    assert "Editable slot" in gps_blank_text
    assert "Repeated context (read-only)" in gps_blank_text

    hal_page = generate_profile(HAL9500, tmp_path / "hal")
    hal_svg = hal_page.with_name("psi_hal9500-full17.svg")
    hal_text = " ".join(ElementTree.parse(hal_svg).getroot().itertext())
    assert "Per-octant preset" in hal_text
    assert "Octant 1" in hal_text
    assert "Ungrouped (active)" in hal_text


def test_dotted_bank_and_acquisition_keys_resolve_evidence_without_dot_splitting():
    from asymmetry.core.instruments.geometry import Explicit, Occurrence, Placement, Rectangle, View
    from asymmetry.core.instruments.schema import (
        Acquisition,
        Channel,
        ChannelGroup,
        ConfigurationPresets,
        Dimension,
        Evidence,
        EvidenceStatus,
        PhysicalBank,
        Preset,
    )

    base = synthetic_profile()
    bank = PhysicalBank(
        "bank.a", "Dotted bank", "Bank with dot in key.", (Dimension("radius", 10.0, "mm"),)
    )
    view = View(
        "view.v1",
        "Primary view",
        "plan",
        "Synthetic view",
        Explicit(
            (
                Placement(Occurrence(channel="ch1"), Rectangle(1.0, 1.0), -1.0, 0.0),
                Placement(Occurrence(channel="ch2"), Rectangle(1.0, 1.0), 1.0, 0.0),
            )
        ),
    )
    config = Acquisition(
        "map.v1",
        "Dotted acquisition",
        (Channel("ch1", 1), Channel("ch2", 2)),
        (view,),
    )
    preset = Preset(
        "Longitudinal.v1",
        (ChannelGroup(1, "F", ("ch1",)), ChannelGroup(2, "B", ("ch2",))),
        1,
        2,
    )
    extra_evidence = (
        Evidence("dimension.bank.a.radius", EvidenceStatus.UNVERIFIED, "Dotted bank radius."),
        Evidence("acquisition.map.v1", EvidenceStatus.UNVERIFIED, "Dotted acquisition map."),
        Evidence("view.map.v1.view.v1", EvidenceStatus.SCHEMATIC, "Dotted view."),
        Evidence("preset.map.v1.Longitudinal.v1", EvidenceStatus.AUTHORED, "Dotted preset."),
    )
    profile = replace(
        base,
        detectors=replace(base.detectors, banks=(bank,), acquisitions=(config,)),
        presets=(ConfigurationPresets("map.v1", (preset,)),),
        sources=replace(base.sources, evidence=(*base.sources.evidence, *extra_evidence)),
    )
    text = profile_rst(profile, {})
    assert "Dimension: Dotted bank — radius" in text
    assert "Acquisition: Dotted acquisition" in text
    assert "View: Primary view" in text
    assert "Preset: Longitudinal.v1" in text


def test_check_generated_directory_normalises_paths_and_detects_retired_artifacts(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from asymmetry.core.instruments import ALC
    from tools import instrument_docs

    assert (
        instrument_docs._default_image_prefix(Path("docs/_generated/instruments"))
        == instrument_docs._default_image_prefix(instrument_docs.DEFAULT_OUTPUT_DIR.resolve())
        == "/_generated/instruments"
    )
    assert instrument_docs._default_image_prefix(tmp_path) == ""

    monkeypatch.setattr(
        instrument_docs,
        "PROFILES",
        {PROFILE.identity.key: PROFILE, ALC.identity.key: ALC},
    )
    monkeypatch.setattr(instrument_docs, "DEFAULT_OUTPUT_DIR", tmp_path)
    assert instrument_docs._default_image_prefix(tmp_path) == "/_generated/instruments"
    instrument_docs._generate_all(tmp_path, image_prefix="/_generated/instruments")
    count, issues = instrument_docs.check_generated_directory(tmp_path)
    assert count == 5 and issues == []

    # Reviewer-owned files (even .svg/.rst/.csv) are never flagged as retired.
    for reviewer_file in ("notes.txt", "reviewer-notes.svg", "notes.rst"):
        (tmp_path / reviewer_file).write_text("reviewer-owned", encoding="utf-8")
    _, issues = instrument_docs.check_generated_directory(tmp_path)
    assert issues == []

    # Retiring a previously generated profile flags its manifest-tracked artifacts.
    monkeypatch.setattr(instrument_docs, "PROFILES", {ALC.identity.key: ALC})
    _, issues = instrument_docs.check_generated_directory(tmp_path)
    assert "retired:isis_emu.rst" in issues
    assert "retired:isis_emu-nexus96.svg" in issues
    assert "retired:isis_emu-nexus96-numbering.svg" in issues
    assert "retired:isis_emu-nexus96-numbering.csv" in issues
    assert not any("reviewer-notes" in issue or "notes.rst" in issue for issue in issues)

    # Re-generating removes retired manifest artifacts while keeping reviewer-owned files.
    instrument_docs._generate_all(tmp_path, image_prefix="/_generated/instruments")
    assert not (tmp_path / "isis_emu.rst").exists()
    assert not (tmp_path / "isis_emu-nexus96.svg").exists()
    assert (tmp_path / "reviewer-notes.svg").read_text(encoding="utf-8") == "reviewer-owned"
    assert (tmp_path / "notes.rst").read_text(encoding="utf-8") == "reviewer-owned"
    _, issues = instrument_docs.check_generated_directory(tmp_path)
    assert issues == []

    page = tmp_path / "psi_alc.rst"
    page.write_text(page.read_text(encoding="utf-8") + "\ndrift\n", encoding="utf-8")
    _, issues = instrument_docs.check_generated_directory(tmp_path)
    assert "stale-or-missing:psi_alc.rst" in issues


def test_musr_page_describes_its_conditional_absent_table_default():
    from asymmetry.core.instruments.isis_musr import PROFILE as MUSR

    text = profile_rst(MUSR, {})
    assert "absent file grouping table on fresh **nexus64**" in text
    assert "explicit **Longitudinal** detector orientation" in text
    assert "Present file tables and saved requests retain precedence" in text


def test_declared_beam_review_uses_resolved_view_projection_and_retains_unknown_sense():
    from asymmetry.core.instruments.geometry import BeamDirection, ViewOrientation

    profile = synthetic_profiles()["multiview"]
    original = profile.detectors.acquisitions[0]
    views = (
        replace(original.views[0], orientation=ViewOrientation((1, 0, 0), (0, 1, 0))),
        replace(original.views[1], orientation=ViewOrientation((1, 0, 0), (0, 1, 0), (0, 0, -1))),
    )
    acquisition = replace(original, beam=BeamDirection((0, 0, 1)), views=views)
    declared = replace(profile, detectors=replace(profile.detectors, acquisitions=(acquisition,)))
    text = profile_rst(declared, {})
    assert "common arrangement frame: ``(0.0, 0.0, 1.0)``" in text
    assert "Beam screen components" in text
    assert "Beam toward component" in text
    assert "Unknown viewing sense remains unknown" in text
    assert "     - (0.0, 0.0)\n     - Unknown" in text
    assert "     - (0.0, 0.0)\n     - -1.0" in text
    assert "common arrangement frame" not in profile_rst(profile, {})


def test_blank_templates_have_one_editable_table_row_per_acquired_slot(tmp_path):
    import csv

    from asymmetry.core.instruments import FLAME, GPS, HAL9500
    from asymmetry.core.instruments.numbering import numbering_template

    for profile in (GPS, FLAME, HAL9500):
        page = generate_profile(profile, tmp_path / profile.identity.key)
        for config in profile.detectors.acquisitions:
            all_ids = set()
            for index, readouts in enumerate(config.readout_sets or (None,)):
                suffix = f"-{readouts.key}" if index else ""
                stem = f"{profile.identity.key.replace('.', '_')}-{config.key}{suffix}-numbering"
                table = page.with_name(stem + ".csv")
                with table.open(newline="") as stream:
                    rows = list(csv.reader(stream))
                slots = numbering_template(profile, config.key)
                if readouts is not None:
                    slots = tuple(slot for slot in slots if slot.channel in readouts.channels)
                assert [row[0] for row in rows[1:]] == [slot.id for slot in slots]
                assert len(set(row[0] for row in rows[1:])) == len(slots)
                assert all(row[1:] == ["", "", ""] for row in rows[1:])
                assert rows[0][-1] == "Physical association / detector label(s), if known"
                labels = list(ElementTree.parse(page.with_name(stem + ".svg")).getroot().itertext())
                assert sum(label == "# ___" for label in labels) == len(slots)
                assert f"Slot prefix: {profile.identity.key}/{config.key}/" in " ".join(labels)
                assert all(slot.channel in labels for slot in slots)
                all_ids.update(slot.id for slot in slots)
            assert all_ids == {slot.id for slot in numbering_template(profile, config.key)}


def test_plain_text_profile_references_render_aps_typography_in_rst_and_html():
    import docutils.core

    from asymmetry.core.instruments import GPS
    from asymmetry.core.instruments.catalog import PROFILES as BUNDLED_PROFILES
    from asymmetry.core.instruments.isis_musr import PROFILE as MUSR

    for profile in BUNDLED_PROFILES:
        for reference in profile.sources.references:
            assert "*" not in reference.title, (
                f"{profile.identity.key}/{reference.key} contains markup in core Reference.title"
            )

    gps_rst = profile_rst(GPS, {})
    assert (
        "* ``gps-paper``: A. Amato *et al.*, Rev. Sci. Instrum. **88**, 093301 (2017) "
        "(`source <https://arxiv.org/abs/1705.10687>`_)."
    ) in gps_rst
    assert "Baker *et al.*" in profile_rst(MUSR, {})

    refs_rst = "References\n----------\n\n" + gps_rst.split("References\n----------\n\n", 1)[1]
    docutils.core.publish_parts(
        refs_rst,
        writer="html5",
        settings_overrides={"halt_level": 2},
    )
    html_body = docutils.core.publish_parts(
        gps_rst,
        writer="html5",
        settings_overrides={"report_level": 5},
    )["html_body"]
    gps_paper_line = next(line for line in html_body.splitlines() if "Rev. Sci. Instrum." in line)
    assert "<em>et al.</em>" in gps_paper_line
    assert "<strong>88</strong>" in gps_paper_line
    assert "*" not in gps_paper_line


def test_diagram_without_matching_preset_groups_or_context_omits_legend(tmp_path):
    from asymmetry.core.instruments.layout import GroupDefinition, PresetGrouping
    from asymmetry.core.instruments.resolve import layout_from_profile
    from asymmetry.core.instruments.schema import ConfigurationPresets
    from tools.instrument_diagram import _build_legend

    grid = synthetic_profiles()["grid"]
    no_preset_profile = replace(
        grid,
        presets=(ConfigurationPresets("test", ()),),
        sources=replace(
            grid.sources,
            evidence=tuple(e for e in grid.sources.evidence if e.fact != "preset.test.Pair"),
        ),
    )
    layout = layout_from_profile(no_preset_profile, "test")
    assert _build_legend(layout, None, {}, blank=False) == ([], None)
    disjoint_preset = PresetGrouping("Disjoint", {1: GroupDefinition("Missing", (99,))}, 1, 1)
    assert _build_legend(layout, disjoint_preset, {99: 1}, blank=False) == ([], None)

    svg_path = tmp_path / "no-legend.svg"
    render_profile_diagram(no_preset_profile, "test", svg_path, blank=False)
    svg_text = " ".join(ElementTree.parse(svg_path).getroot().itertext())
    assert "preset" not in svg_text
    assert "Ungrouped (active)" not in svg_text
    assert "Repeated context" not in svg_text
