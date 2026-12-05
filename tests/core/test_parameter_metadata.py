"""Tests for centralized parameter metadata and registry coverage."""

from __future__ import annotations

import pytest

from asymmetry.core.fitting.composite import COMPONENTS, CompositeModel
from asymmetry.core.fitting.models import MODELS
from asymmetry.core.fitting.parameter_models import (
    PARAMETER_MODEL_COMPONENTS,
    ParameterCompositeModel,
)
from asymmetry.core.fitting.parameters import get_param_info


def test_get_param_info_known_parameter_has_rich_formats() -> None:
    info = get_param_info("Lambda")
    assert info.plain == "Lambda"
    assert info.unicode == "λ"
    assert info.latex == r"$\lambda$"
    assert info.gle == r"\lambda"
    assert info.unit == "µs⁻¹"


@pytest.mark.parametrize(
    ("name", "plain", "unicode", "latex", "gle", "unit"),
    [
        ("lambda_L", "lambda_L", "λ_L", r"$\lambda_L$", r"\lambda_{L}", "µs⁻¹"),
        ("ratio", "ratio", "r", r"$r$", r"{\it r}", None),
        ("delta_frequency", "delta_frequency", "Δf", r"$\Delta f$", r"\Delta{\it f}", "MHz"),
        ("theta_h", "theta_h", "θ_h", r"$\theta_h$", r"\theta_{h}", "°"),
        ("phi_h", "phi_h", "φ_h", r"$\phi_h$", r"\phi_{h}", "°"),
    ],
)
def test_get_param_info_overhauser_powder_params_have_rich_formats(
    name: str, plain: str, unicode: str, latex: str, gle: str, unit: str | None
) -> None:
    info = get_param_info(name)
    assert info.plain == plain
    assert info.unicode == unicode
    assert info.latex == latex
    assert info.gle == gle
    assert info.unit == unit
    assert info.default_min == 0.0
    assert info.description is not None


def test_get_param_info_shape_factor_a_has_expected_defaults() -> None:
    info = get_param_info("shape_factor_a")
    assert info.plain == "shape_factor_a"
    assert info.latex == r"$a_{\mathrm{shape}}$"
    assert info.default_min == 0.0
    assert info.description is not None


def test_get_param_info_registry_entries_not_shadowed_by_fraction_pattern() -> None:
    # f_cut, f_dip, f_quad are real registered muonium parameters that happen to
    # match the f_<Component> fraction-weight naming pattern. The registry
    # lookup must win so these keep their own description/unit rather than
    # being shadowed by fabricated fraction-weight metadata.
    f_cut = get_param_info("f_cut")
    assert f_cut.description == (
        "Lorentzian cutoff frequency damping high-frequency muonium lines (0 disables it)."
    )
    assert f_cut.unit == "MHz"

    f_dip = get_param_info("f_dip")
    assert f_dip.description == (
        "Dipolar coupling frequency between the muon and the spin-J nucleus."
    )
    assert f_dip.unit == "MHz"

    f_quad = get_param_info("f_quad")
    assert (
        f_quad.description == "Signed coefficient of I_z² in the axial spin-J Hamiltonian, in MHz."
    )
    assert f_quad.unit == "MHz"


def test_get_param_info_fraction_weight_name() -> None:
    # f_<Component> fraction weights are synthesized (not registered): a
    # component-labelled symbol, a [0, 1] floor, and a description.
    info = get_param_info("f_Oscillatory")
    assert info.plain == "f_Oscillatory"
    assert info.latex == r"$f_{\mathrm{Oscillatory}}$"
    assert info.default_min == 0.0
    assert info.description == "Fractional weight of the Oscillatory term."


def test_get_param_info_fraction_weight_disambiguated_name() -> None:
    # A _<n> suffix merges into the subscript rather than double-subscripting.
    info = get_param_info("f_Gaussian_2")
    assert info.plain == "f_Gaussian_2"
    assert info.latex == r"$f_{\mathrm{Gaussian},2}$"
    assert info.default_min == 0.0


def test_signed_baseline_params_have_no_lower_bound() -> None:
    # A_bg is a signed DC baseline of the asymmetry: a 2-group F–B transverse-
    # field asymmetry sits on a large negative offset, so a 0 lower bound would
    # clamp the fit. It (and its indexed variants) must default to −inf.
    assert get_param_info("A_bg").default_min is None
    assert get_param_info("A_bg_2").default_min is None
    # Other signed baseline / offset / polynomial-constant params likewise.
    for name in ("baseline", "c0", "c1", "bg", "slope"):
        assert get_param_info(name).default_min is None, name


def test_positive_definite_params_keep_zero_lower_bound() -> None:
    # Amplitudes, relaxation rates and widths are physically non-negative and
    # must keep their 0 floor (only genuinely-signed baselines were relaxed).
    for name in ("A", "A0", "Lambda", "sigma", "Delta"):
        assert get_param_info(name).default_min == 0.0, name


def test_indexed_gaussian_width_keeps_zero_lower_bound() -> None:
    # A Gaussian/Kubo-Toyabe width enters the model squared, so an unbounded
    # minimiser can flip its sign at identical chi-squared. In a real composite
    # the width parameter is index-suffixed (``sigma_1`` / ``Delta_1``); the 0
    # floor that removes the sign degeneracy must survive that suffixing so the
    # GUI parameter table seeds COL_MIN = 0 for it. Regression for the TRSB
    # (Re6Zr) Gaussian-KT / rotating-Gaussian fits.
    for name in ("sigma_1", "sigma_2", "Delta_1", "Delta_3"):
        assert get_param_info(name).default_min == 0.0, name


def test_get_param_info_indexed_parameter_preserves_formats() -> None:
    info = get_param_info("A0_2")
    assert info.plain == "A0_2"
    assert info.unicode == "A₀_2"
    # An existing subscript merges with the index — a naive suffix would give
    # the invalid double subscript $A_0_{2}$, which mathtext rejects.
    assert info.latex == r"$A_{0,2}$"
    assert info.gle == r"{\it A}_{0,2}"
    assert info.unit == "%"


def test_gle_labels_use_native_gle_markup_without_latex_math_mode() -> None:
    for name in ["A0", "A_bg", "Lambda", "sigma", "Delta", "phase", "frequency"]:
        info = get_param_info(name)
        assert "$" not in info.gle


def test_gle_labels_convert_microsecond_inverse_unit_safely() -> None:
    info = get_param_info("Lambda")
    label = info.gle_label()
    assert "\\mus" not in label
    assert "{\\rm \\mu}s^{-1}" in label


def test_gle_labels_keep_space_between_greek_symbol_and_unit() -> None:
    info = get_param_info("Lambda")
    assert info.gle_label().startswith(r"\lambda{} (")


def test_models_registry_has_param_info_for_all_param_names() -> None:
    for model in MODELS.values():
        assert set(model.param_names) == set(model.param_info)


def test_composite_components_have_param_info_for_all_param_names() -> None:
    for component in COMPONENTS.values():
        assert set(component.param_names) == set(component.param_info)


def test_parameter_model_components_have_param_info_for_all_param_names() -> None:
    for component in PARAMETER_MODEL_COMPONENTS.values():
        assert set(component.param_names) == set(component.param_info)


def test_composite_model_propagates_indexed_param_info() -> None:
    model = CompositeModel(["Exponential", "Exponential"], operators=["+"])
    assert model.param_info["A_1"].latex == r"$A_{1}$"
    assert model.param_info["Lambda_2"].latex == r"$\lambda_{2}$"
    assert model.param_info["A_1"].unit == "%"


def test_parameter_composite_model_keeps_component_specific_units() -> None:
    assert get_param_info("A").unit == "%"
    model = ParameterCompositeModel(["DiffusionLF_2D"], operators=[])
    assert model.param_info["A"].unit == "µs⁻¹"
    assert "2π A_hf" in (model.param_info["A"].description or "")

    indexed = ParameterCompositeModel(["DiffusionLF_2D", "DiffusionLF_3D"], operators=["+"])
    assert indexed.param_info["A_1"].unit == "µs⁻¹"
    assert indexed.param_info["A_2"].unit == "µs⁻¹"
    assert "2π A_hf" in (indexed.param_info["A_1"].description or "")


def test_diffusion_and_ballistic_lf_coupling_unit_and_description() -> None:
    for name in (
        "DiffusionLF_1D",
        "DiffusionLF_2D",
        "DiffusionLF_3D",
        "BallisticLF_1D",
        "BallisticLF_2D",
        "BallisticLF_3D",
    ):
        comp = PARAMETER_MODEL_COMPONENTS[name]
        assert comp.param_info["A"].unit == "µs⁻¹", name
        assert comp.param_info["A"].default_min == 0.0, name
        desc = comp.param_info["A"].description or ""
        assert "angular" in desc.lower(), name
        assert "2π A_hf" in desc, name


def test_nu_unit_distinguishes_time_domain_from_redfield_and_critical() -> None:
    assert get_param_info("nu").unit == "µs⁻¹"
    for name in (
        "DynamicGaussianKT",
        "DynamicLorentzianKT",
        "Keren",
        "Abragam",
        "DynamicFmuF",
    ):
        assert COMPONENTS[name].param_info["nu"].unit == "µs⁻¹", name
    assert PARAMETER_MODEL_COMPONENTS["Redfield"].param_info["nu"].unit == "MHz"
    assert PARAMETER_MODEL_COMPONENTS["CriticalDivergence"].param_info["nu"].unit == "dimensionless"


def test_abragam_supports_tf_as_well_as_zf_and_lf() -> None:
    from asymmetry.core.fitting.component_tags import FieldGeometry

    assert COMPONENTS["Abragam"].field_geometries == frozenset(
        {FieldGeometry.ZF, FieldGeometry.TF, FieldGeometry.LF}
    )


def test_latex_equations_respect_angular_gyromagnetic_and_aniso_muonium_conventions() -> None:
    for name in ("OscillatoryField", "VortexLattice", "VortexLatticePowder"):
        eq = COMPONENTS[name].latex_equation
        assert r"2\pi" not in eq, (name, eq)
        assert r"\gamma_\mu" in eq, (name, eq)

    tf_eq = COMPONENTS["MuoniumTF"].latex_equation
    assert r"2\pi A_\mu" in tf_eq
    assert r"|w_{ij}|" in tf_eq
    assert r"|E_i-E_j|" in tf_eq

    low_tf_eq = COMPONENTS["MuoniumLowTF"].latex_equation
    assert r"|w_{12}|" in low_tf_eq
    assert r"|w_{23}|" in low_tf_eq
    assert r"|E_i-E_j|" in low_tf_eq

    assert r"2\pi A_{\mathrm{hf}}" in PARAMETER_MODEL_COMPONENTS["MuRepolarisation"].latex_equation

    high_tf_eq = COMPONENTS["MuoniumHighTF"].latex_equation
    assert r"|\nu_{12}|" in high_tf_eq
    assert r"|\nu_{34}|" in high_tf_eq
    assert r"\nu_{12}+\nu_{34}=A_\mu" in high_tf_eq

    aniso_eq = COMPONENTS["MuoniumHighTFAniso"].latex_equation
    assert r"|\nu_{12}(\theta)|" in aniso_eq
    assert r"|\nu_{34}(\theta)|" in aniso_eq
    assert r"\frac{d}{2}" not in aniso_eq

    redfield = PARAMETER_MODEL_COMPONENTS["Redfield"]
    assert "gamma_mu/(2*pi)" in redfield.formula_template
    assert r"\gamma_\mu |B|" in redfield.latex_equation
    assert "f_mu" in redfield.description
    assert "omega_mu" not in redfield.description

    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("agg")
    for eq in (tf_eq, low_tf_eq, high_tf_eq, aniso_eq, redfield.latex_equation):
        parser.parse(f"${eq}$")

    from asymmetry.core.fitting.component_docs import get_component_applicability
    from asymmetry.core.utils.constants import (
        FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T,
        PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T,
    )

    assert "2π A_hf/(γe + γµ)" in get_component_applicability("MuoniumHighTF")
    proton_doc = get_component_applicability("ProtonDipole")
    assert "ten times weaker" not in proton_doc
    expected_pct = (
        PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T / FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T - 1.0
    ) * 100.0
    assert f"{PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T:.3f} MHz/T" in proton_doc
    assert f"{FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T:.3f} MHz/T" in proton_doc
    assert f"{expected_pct:.1f}% larger" in proton_doc


def test_get_param_info_free_text_name_stays_out_of_mathtext() -> None:
    """Regression: unknown free-text quantity names (the integral scan's
    'Integral asymmetry (%)') were wrapped in $...$, and matplotlib's
    mathtext parser raised at draw time on the spaces and '%'."""
    info = get_param_info("Integral asymmetry (%)")
    assert "$" not in info.latex
    assert info.latex == "Integral asymmetry (%)"

    # The mathtext parser itself must accept the resulting axis label.
    from matplotlib.mathtext import MathTextParser

    label = info.latex_label()
    if "$" in label:  # pragma: no cover — guarded above
        MathTextParser("agg").parse(label)

    # Clean unknown symbols keep the mathtext wrapping.
    assert get_param_info("Zeta").latex == "$Zeta$"


def test_component_references_match_primary_sources_and_doc_sync() -> None:
    from asymmetry.core.fitting.component_docs import get_component_references

    for name in ("ProtonDipole", "ElectronDipole", "DipolarPairField"):
        refs = "\n".join(get_component_references(name, kind="fit"))
        assert "Meier, Hyperfine Interact. 18, 427 (1984)" in refs, name
        assert "Muon Spectroscopy: An Introduction" in refs, name
        assert "Abragam" not in refs, name
    assert "Abragam" in "\n".join(get_component_references("Abragam", kind="fit"))

    for name in ("FmuF_Linear", "FmuF_General", "FmuF_Triangle", "DynamicFmuF"):
        refs = "\n".join(get_component_references(name, kind="fit"))
        assert "Brewer et al., Phys. Rev. B 33, 7813 (1986)" in refs, name
        assert "Lancaster et al., Phys. Rev. Lett. 99, 267601 (2007)" in refs, name
        assert "Möller" in refs and "121108(R) (2013)" in refs, name
        assert "56, 2720 (1986)" not in refs, name

    for name in ("VortexLattice", "VortexLatticePowder"):
        refs = "\n".join(get_component_references(name, kind="fit"))
        assert "Kadono et al., Phys. Rev. B 76, 094501 (2007)" in refs, name

    for name in (
        "DiffusionLF_1D",
        "DiffusionLF_2D",
        "DiffusionLF_3D",
        "BallisticLF_1D",
        "BallisticLF_2D",
        "BallisticLF_3D",
    ):
        refs = "\n".join(get_component_references(name, kind="parameter_model"))
        assert "F. L. Pratt et al., J. Phys.: Conf. Ser. 2462, 012038 (2023)." in refs, name
        assert "F. L. Pratt, J. Phys.: Conf. Ser." not in refs, name
    diff_2d_refs = "\n".join(get_component_references("DiffusionLF_2D", kind="parameter_model"))
    assert "Wu et al., Phys. Rev. Lett. 135, 046704 (2025)" in diff_2d_refs
