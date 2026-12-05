"""PSI GPD identity without an invented acquisition map or geometry."""

from asymmetry.core.instruments.schema import (
    Defaults,
    Detectors,
    Evidence,
    EvidenceStatus,
    Identity,
    InstrumentProfile,
    Recognition,
    Reference,
    Review,
    Source,
    Sources,
)

PROFILE = InstrumentProfile(
    identity=Identity("psi.gpd", "PSI", "GPD", "1", "GPD", "GPD", "muE1"),
    source=Source(
        "continuous",
        "Continuous decay-channel muon beam accepting positive or negative muons; no universal surface-muon charge assumption.",
    ),
    recognition=Recognition(("GPD",), ("gpd",)),
    detectors=Detectors((), (), ()),
    presets=(),
    quirks=(
        "Decay-channel runs may use positive or negative muons; charge and polarity remain run-specific.",
    ),
    defaults=Defaults(),
    sources=Sources(
        (Reference("instrument-page", "PSI GPD context", "https://www.psi.ch/en/smus/gpd"),),
        (
            Evidence(
                "identity",
                EvidenceStatus.UNVERIFIED,
                "Preserved instrument/beamline metadata identity; exact historical export applicability is not independently established here.",
            ),
            Evidence(
                "source",
                EvidenceStatus.UNVERIFIED,
                "Continuous decay-channel context; no source or timing fallback is applied by this declaration.",
                "instrument-page",
                "Instrument overview",
            ),
            Evidence(
                "recognition",
                EvidenceStatus.UNVERIFIED,
                "Preserved PSI metadata/filename identity; generic drawing requires the actual acquired count.",
            ),
            Evidence(
                "physical.banks", EvidenceStatus.UNVERIFIED, "No physical bank map is declared."
            ),
            Evidence(
                "physical.elements",
                EvidenceStatus.UNVERIFIED,
                "No physical element map is declared.",
            ),
            Evidence(
                "quirks",
                EvidenceStatus.UNVERIFIED,
                "Charge-agnostic metadata convention; individual export formats and detector maps remain unverified.",
            ),
            Evidence(
                "defaults",
                EvidenceStatus.AUTHORED,
                "No geometry or scientific grouping preset is invented.",
            ),
        ),
    ),
    review=Review("1", "Metadata-only identity."),
)
