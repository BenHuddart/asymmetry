"""PSI LEM identity without an invented acquisition map or geometry."""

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
    identity=Identity("psi.lem", "PSI", "LEM", "1", "LEM", "LEM", "muE4"),
    source=Source(
        "continuous",
        "Continuous low-energy muon beam; source family does not specify implantation energy, run preparation, or timing.",
    ),
    recognition=Recognition(("LEM",), ("lem",)),
    detectors=Detectors((), (), ()),
    presets=(),
    quirks=(
        "Low-energy muon implantation parameters and moderator settings are run-specific and not inferred from instrument identity.",
    ),
    defaults=Defaults(),
    sources=Sources(
        (Reference("instrument-page", "PSI LEM context", "https://www.psi.ch/en/smus/lem"),),
        (
            Evidence(
                "identity",
                EvidenceStatus.UNVERIFIED,
                "Preserved instrument/beamline metadata identity; exact historical export applicability is not independently established here.",
            ),
            Evidence(
                "source",
                EvidenceStatus.UNVERIFIED,
                "Continuous low-energy muon context; no source or timing fallback is applied by this declaration.",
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
                "Metadata-only convention; LEM export formats and detector layouts remain unverified.",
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
