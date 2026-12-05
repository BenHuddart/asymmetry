"""ISIS review pages expose the same declared maps and their scientific limits."""

from xml.etree import ElementTree

import pytest

from asymmetry.core.instruments.isis_hifi import PROFILE as HIFI
from asymmetry.core.instruments.isis_musr import PROFILE as MUSR
from tools.instrument_docs import PROFILES, generate_profile


@pytest.mark.parametrize("profile", [HIFI, MUSR])
def test_isis_review_page_and_labelled_diagram_disclose_unverified_mapping(tmp_path, profile):
    assert PROFILES[profile.identity.key] is profile
    page = generate_profile(profile, tmp_path)
    text = page.read_text()
    assert "No instrument-scientist review recorded" in text
    expected_beamline = (
        "HiFi beamline (ISIS muon facility)"
        if profile is HIFI
        else "MuSR beamline (ISIS muon facility)"
    )
    assert f"Beamline: **{expected_beamline}**." in text
    assert "exact export wiring has not been independently established" in text
    assert "initial alpha=1 are Asymmetry conventions" in text
    assert "Unconditional default-preset application on fresh load: **no**" in text
    assert "d1–d32" in text
    assert "d33–d64" in text
    assert "c1–c32" in text
    assert "c33–c64" in text
    assert "Beam direction in the common arrangement frame: ``(0.0, 0.0, 1.0)``." in text
    image = page.with_name(page.stem + "-nexus64.svg")
    labels = list(ElementTree.parse(image).getroot().itertext())
    assert all(str(number) in labels for number in range(1, 65))
    assert "Longitudinal preset" in labels
    assert "Beam" in labels
    import csv

    with page.with_name(page.stem + "-nexus64-numbering.csv").open(newline="") as stream:
        assert len(list(csv.reader(stream))) == 65
    legacy_grouping = (
        "Matching single-period NeXus V1 **nexus64** data with an "
        "all-zero grouping table and **Longitudinal** detector orientation "
        "use the **Longitudinal** preset."
    )
    if profile is HIFI:
        assert legacy_grouping in text
        assert "Half-sector angular offset is inferred" in text
        assert "HiFi-User-Manual.pdf" in text
    else:
        assert "all-zero grouping table" not in text
        assert "Forward=33–64 and backward=1–32" in text
        assert "downstream (Backward, 1–32) and upstream (Forward, 33–64)" in text
        assert "Backward (LF ref)" in labels
        assert "Forward (LF ref)" in labels
        assert "Viewed from downstream looking upstream" in text
        assert "rotates physically by 90°" in text
        assert "Top = 17–24, 49–56 and Bottom = 1–8, 33–40 remain invariant" in text
        assert "https://www.isis.stfc.ac.uk/Pages/MuSR.aspx" in text
        assert "Section 2.1–2.2, Fig. 1, p. 5; Section 2.6.1, p. 12; Fig. 9, p. 13" in text
        assert "no Left-Right preset" in text
        assert "Instrument rotation and applied-field orientation remain run-specific" in text
