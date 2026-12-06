"""Human-readable applicability notes and literature references for fit components.

Each user-facing component carries:

* an **applicability** paragraph — a concise statement of when the model is
  physically relevant (shown in the component-info dialog), written with
  rendered symbols (Greek letters, unicode sub/superscripts) rather than
  ASCII names; and
* a short **reference list** in APS style, citing the original literature for
  the functional form (shown directly below the applicability).

Expressions are kept consistent with the conventions of Blundell, De Renzi,
Lancaster & Pratt, *Muon Spectroscopy: An Introduction* (OUP, 2022), but the
user-facing text cites the primary sources rather than textbook equation
numbers.
"""

from __future__ import annotations

from asymmetry.core.utils.constants import (
    FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T,
    PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T,
)

_PROTON_OVER_FLUORINE_PCT = (
    PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T / FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T - 1.0
) * 100.0

PARAMETER_MODEL_APPLICABILITY: dict[str, str] = {
    "Constant": (
        "Use when the fitted parameter is effectively independent of x over the selected range. "
        "This is often a baseline model for testing whether more complex trends are justified by data."
    ),
    "Linear": (
        "Use for first-order monotonic trends where the parameter changes approximately linearly with x. "
        "It is usually appropriate over narrow windows where curvature is not yet significant."
    ),
    "Polynomial": (
        "Use as a flexible empirical trend or background up to fifth order in x when no physical model "
        "is available. Fix the coefficients of unused orders at 0 to fit lower orders (for a quadratic, "
        "fix c₃–c₅). Polynomials extrapolate poorly: keep the order as low as the residuals allow and "
        "interpret the coefficients only within the fitted window."
    ),
    "Cubic": (
        "Use as the curved or sloping background under an avoided-level-crossing (ALC) field scan, where "
        "a straight line cannot follow the off-resonance baseline. Fitted over the non-resonant regions and "
        "subtracted before the resonance peak is fitted. It is a well-conditioned third-order restriction of "
        "the general Polynomial; like any polynomial background it extrapolates poorly outside the fitted window."
    ),
    "Quartic": (
        "Use as a fourth-order ALC/µLCR background when a cubic cannot follow the off-resonance baseline — "
        "one order above Cubic for mildly steeper repolarisation envelopes. Fitted over the non-resonant "
        "regions and subtracted before the resonance peaks are fitted. Keep the order as low as the residuals "
        "allow; like any polynomial background it extrapolates poorly outside the fitted window."
    ),
    "Quintic": (
        "Use as a fifth-order ALC/µLCR background for steep off-resonance baselines that a cubic or quartic "
        "leaves curved. Fitted over the non-resonant regions and subtracted before the resonance peaks are "
        "fitted. It is the general Polynomial restricted to a baseline role; keep the order as low as the "
        "residuals allow, and interpret the coefficients only within the fitted window."
    ),
    "Sextic": (
        "Use as a sixth-order ALC/µLCR background for the steep muonium-repolarisation envelope of a "
        "radical µLCR scan (e.g. a 0–3 T repolarisation curve), where lower orders leave the resonance dips "
        "riding on a curved residual. Fitted over the non-resonant regions and subtracted before the peaks "
        "are fitted. It is the highest baseline order offered; keep the order as low as the residuals allow, "
        "as a polynomial background extrapolates poorly outside the fitted window."
    ),
    "PowerLaw": (
        "Use near scale-invariant regimes or crossover windows where the observable follows a power law. "
        "It is especially useful for phenomenological critical-like behavior without a full microscopic model. "
        "When a width-like quantity rides on a background that adds in quadrature rather than linearly, use "
        "PowerLawQuadBG (equivalently PowerLaw ⊕ Constant) instead of an additive constant."
    ),
    "PowerLawQuadBG": (
        "Use when a power-law signal combines with a constant background in quadrature, "
        "y = √((a·|x|ⁿ)² + BG²), as for width-like quantities (relaxation rates, linewidths) whose "
        "independent broadening channels add as squares. Unlike an additive constant, the curve "
        "saturates smoothly at BG where the power-law term is small; prefer PowerLaw with an additive "
        "constant when the background is a genuine offset of the observable itself. This fixed "
        "component is exactly the composite PowerLaw ⊕ Constant (the quadrature combinator), with BG "
        "mapping to the constant term and the power law's own additive constant fixed at 0; reach for "
        "the ⊕ form when either side is a richer model than a bare power law or constant."
    ),
    "ExponentialDecay": (
        "Use for relaxation toward an asymptote with a characteristic x-scale τ. "
        "This form is common for activated suppression or screening effects that saturate at large x."
    ),
    "Arrhenius": (
        "Use for thermally activated processes where an energy barrier controls the trend versus "
        "temperature: y = a·exp(−Eₐ/k_B·T). The fitted Eₐ can be interpreted as an activation energy."
    ),
    "CriticalDivergence": (
        "Use close to a critical temperature where a quantity grows strongly as |T − Tc| decreases. "
        "The exponent ν captures the divergence rate and should be interpreted within the fitted range only."
    ),
    "OrderParameter": (
        "Use for a magnetic order parameter that grows continuously below an ordering temperature Tc and "
        "vanishes above it, such as a spontaneous precession frequency, internal field, or ordered-moment-like "
        "asymmetry tracked across a second-order transition. The amplitude y₀ is the saturated T = 0 value (in "
        "the unit of the trended observable), β is the critical exponent (about 0.33–0.37 for 3D "
        "Heisenberg/Ising magnets and 0.5 for mean field), and the shape exponent α controls the departure from "
        "a pure power law away from Tc; fix α = 1 to fit the near-Tc power law y₀(1 − T/Tc)^β. The model is "
        "exactly zero for T ≥ Tc, so include the ordered-phase points and let Tc fall within the fitted range. "
        "It is not appropriate for diverging quantities (use CriticalDivergence instead) or for first-order "
        "transitions."
    ),
    "FermiStep": (
        "Use for a smooth step in an observable across a transition, most often the weak-transverse-field "
        "(wTF) paramagnetic asymmetry or the zero-field 1/3 tail tracked through a magnetic ordering "
        "temperature, where the step height measures the magnetic volume fraction. A₁ and A₂ are the "
        "low- and high-temperature plateaus (in the unit of the trended observable; either may be the larger), "
        "Tc is the midpoint where the curve is halfway between them, and ΔT is the width — the 10–90 % rise "
        "spans about 4.4 ΔT. The midpoint need not coincide with the ordering temperature itself, and a broad "
        "ΔT is a fitted step width, not a unique diagnosis of local transition-temperature variation. Use "
        "OrderParameter instead for a quantity that grows continuously from zero, such as a precession "
        "frequency."
    ),
    "Redfield": (
        "Defined field dependence λ(B)=D²/[2ν(1+(fµ/ν)^m)], with cyclic fµ=(γµ/2π)B. "
        "For m=2 it represents a single exponential angular-frequency correlation under "
        "r=2πν and Δ=√(π/2)D, where r is the inverse correlation time and Δ its component width. "
        "The physical Redfield interpretation requires motional narrowing; other m values are empirical."
    ),
    "MuRepolarisation": (
        "Use for the longitudinal-field repolarisation of isotropic muonium: the time-averaged muon "
        "polarization rises from half the muonium amplitude at B = 0 to the full amplitude once "
        "B ≫ B₀ = A_hf/(gₑ + gµ), with cyclic g=γ/(2π) in MHz/G, on top of a field-independent diamagnetic baseline a_Dia. Fit it to "
        "initial- or integral-asymmetry LF scans (e.g. built with the integral-vs-field observable) to "
        "estimate the hyperfine constant A_hf when the muonium precession is too fast to resolve — the "
        "standard method for large hyperfine couplings. It assumes an isotropic hyperfine interaction "
        "and time-averaged observation; anisotropic or chemically reacting muonium states distort the "
        "curve, and any missing fraction appears as a reduced a_Mu."
    ),
    "Lorentzian": (
        "Use for field response with a central peak and a characteristic width B₀. "
        "This is a compact phenomenological shape for broad resonant-like suppression away from center."
    ),
    "GaussianLCR": (
        "Defined Gaussian peak for localised avoided-level-crossing features around B₀. "
        "B_wid is its standard-deviation field width and f its height. ALC spectroscopy motivates "
        "the fit shape; this component does not solve a quadrupolar spin Hamiltonian."
    ),
    "LorentzianLCR": (
        "Use as a phenomenological Lorentzian alternative to GaussianLCR for resonance peaks. "
        "The fitted width alone does not distinguish lifetime from inhomogeneous broadening."
    ),
    "LorentzianLCRPair": (
        "Use for a red/green (differential) ALC scan, where the green − red integral asymmetry of each "
        "run is fitted rather than either period alone. The red period's field sits ΔB below the green "
        "one, so each resonance appears twice with opposite signs: the line at B₀ and its copy ΔB above. "
        "Hold ΔB at the field step between the periods that the run files record: with ΔB free the fit is degenerate "
        "when the field step is comparable to the line width, since a closer pair with a larger f "
        "describes the same sparsely sampled lobes."
    ),
    "DiffusionLF_1D": (
        "Use when longitudinal-field relaxation is governed by spin excitations diffusing in effectively one "
        "dimension, such as transport along chains or channel-like pathways. The 1D spectral density gives the "
        "characteristic λ ∝ ω^(−1/2) low-frequency divergence that distinguishes 1D diffusion on a field scan."
    ),
    "DiffusionLF_2D": (
        "Use when longitudinal-field relaxation is governed by diffusion on layered or planar pathways. "
        "This model is suited to quasi-two-dimensional transport in anisotropic materials."
    ),
    "DiffusionLF_3D": (
        "Use for isotropic or weakly anisotropic bulk diffusion in three dimensions. "
        "It is the natural diffusion baseline when no reduced dimensionality is evident."
    ),
    "BallisticLF_1D": (
        "Use when longitudinal-field relaxation is governed by effectively one-dimensional ballistic "
        "transport, such as spinon propagation along chains. The 1D ballistic model is the relevant choice "
        "when λ versus B is logarithmic on a semilog field axis, in contrast to the power-law signature of "
        "diffusive transport."
    ),
    "BallisticLF_2D": (
        "Use when excitations propagate ballistically within an effectively two-dimensional manifold. "
        "This form is appropriate for coherent in-plane transport where a diffusive random-walk picture is "
        "not justified."
    ),
    "BallisticLF_3D": (
        "Use for three-dimensional ballistic transport with coherent propagation across the active volume. "
        "It is the ballistic analogue of the 3D diffusion model when reduced dimensionality is not physically "
        "motivated."
    ),
    "Lambda_bg": (
        "Use as an additive field-independent relaxation background for λ-like observables. "
        "It is commonly combined with explicit field-dependent terms to capture residual broadening."
    ),
    "RFResonanceMuP": (
        "Use to fit a field-swept RF-µSR resonance scan of a muoniated radical (muon + electron + "
        "one dominant proton, e.g. cyclohexadienyl C₆H₆Mu) and extract the muon and proton hyperfine "
        "couplings A_µ and A_p simultaneously. The defined response is two Lorentzian peaks at "
        "fields B₁, B₂ where, at the fixed RF frequency ν_RF, a selected "
        "RF-driven muon-spin-flip transition of the three-spin Hamiltonian matches ν_RF; these are "
        "defined from selected sorted-energy gaps of an exact Hamiltonian diagonalisation, rather than the high-field-limit linear relation, which is "
        "inaccurate at the low fields (hundreds of G) typical of these scans. The mean field tracks "
        "A_µ and the splitting tracks A_p. Set ampl negative to fit resonance dips (the Red−Green "
        "observable); hold ν_RF fixed at the applied frequency and give A_µ, A_p starting values "
        "near the expected couplings, since the resonance condition is nonlinear. The selected branches "
        "do not calculate RF transition strengths, populations, or every visible resonance."
    ),
    "SC_SWave": (
        "Use for superconductors consistent with a single isotropic, fully gapped order parameter. "
        "It is the standard baseline for nodeless BCS-like superfluid-density behavior: σ(T) saturates "
        "exponentially at low temperature, reflecting the absence of low-energy quasiparticles."
    ),
    "SC_DWave": (
        "Use for nodal d-wave candidates where low-temperature quasiparticle excitations remain significant. "
        "The line nodes give σ(T) a linear low-temperature slope rather than activated saturation, which is "
        "the key qualitative difference from s-wave forms."
    ),
    "SC_AnisotropicS_Cos4": (
        "Use for anisotropic nodeless gaps with fourfold modulation on the Fermi surface. "
        "The anisotropy parameter controls angular variation while preserving an s-wave-like symmetry class."
    ),
    "SC_NonmonotonicD": (
        "Defined gap basis β*cos(2phi)+(1-β)*cos(6phi) with the declared a=4/3 temperature law. "
        "The gap coefficient multiplies this basis; it is not necessarily a normalised maximum gap. "
        "Methodology references do not certify this entire parameterisation for a particular material."
    ),
    "SC_SPlusG": (
        "Use for anisotropic singlet s+g phenomenology when pure isotropic s-wave and pure d-wave are both "
        "too restrictive. This model captures strong angular modulation while retaining a single "
        "superconducting channel."
    ),
    "SC_PWaveAxial": (
        "Defined two-dimensional cos(phi) gap-magnitude example. It does not compute a full "
        "three-dimensional axial p-wave response tensor or establish odd-parity pairing."
    ),
    "SC_ExtendedS": (
        "Defined extended-s gap-magnitude example based on |cos(2phi)|. The thermal kernel is "
        "insensitive to gap sign, so agreement with a fitted density does not distinguish it from "
        "a d-wave basis with the same magnitude."
    ),
    "SC_AlphaModel": (
        "Use when a single-gap BCS temperature dependence is retained but the coupling strength differs from "
        "weak coupling. The α parameter rescales the gap ratio and can emulate strong-coupling effects."
    ),
    "SC_TwoGap_SS": (
        "Use when two distinct nodeless superconducting gaps contribute to the measured response, as in "
        "multiband superconductors. The weight parameter partitions spectral contribution between the two "
        "gap channels."
    ),
    "SC_TwoGap_SD": (
        "Use for mixed-symmetry two-gap interpretations combining s-wave and d-wave components. "
        "This is appropriate when neither pure s-wave nor pure d-wave forms fit the full temperature range."
    ),
    "SC_SWave_Q": (
        "Use when superconducting and normal contributions combine in quadrature with an s-wave kernel. "
        "It is suitable when linewidth sources are independent and add as variances rather than linearly."
    ),
    "SC_DWave_Q": (
        "Use when superconducting and normal contributions combine in quadrature with a d-wave kernel. "
        "It captures nodal-gap temperature dependence while preserving quadrature mixing assumptions."
    ),
    "SC_SPlusG_Q": (
        "Use when an s+g anisotropic gap is required and superconducting/non-superconducting linewidth "
        "channels are modeled as independent Gaussian contributions that add in quadrature."
    ),
}

FIT_COMPONENT_APPLICABILITY: dict[str, str] = {
    "Exponential": (
        "Use for homogeneous dynamic relaxation with a single dominant rate λ, as produced by rapidly "
        "fluctuating local fields in the motional-narrowing regime, or by a dilute (Lorentzian) distribution "
        "of static fields in transverse field. It is usually the first model tested for paramagnetic or "
        "fluctuation-dominated signals."
    ),
    "Gaussian": (
        "Use for static Gaussian frequency broadening, or for the early-time approximation to a static "
        "Gaussian zero-field response. The component is A·exp[−(σt)²]. For a per-component angular-field "
        "width Δ, the zero-field early-time match: σ = Δ; transverse-field envelope: σ = Δ/√2. The full "
        "zero-field dip and ⅓ tail require StaticGKT_ZF. Large widths can reflect short muon–nucleus "
        "distances, several sites, or electronic moments."
    ),
    "Oscillatory": (
        "Use for coherent muon spin precession at a well-defined frequency ν, e.g. from long-range magnetic "
        "order in zero field (where ν = γµB_int/2π acts as an order parameter) or from an applied transverse "
        "field. Compose with a relaxation component to describe dephasing from field inhomogeneity or "
        "dynamics."
    ),
    "OscillatoryField": (
        "Use when precession is more naturally parameterized by the local or applied field B than by "
        "frequency, with ν = γµB/2π. This is convenient when field is the controlled experimental variable. "
        "For a transverse-field muonium experiment, model the central diamagnetic Mu⁺ line with this "
        "component and add MuoniumTF for the Mu⁰ satellites."
    ),
    "Bessel": (
        "Use for magnets with incommensurate order, such as spin-density-wave states, where muons sample the "
        "full (Overhauser) distribution of local fields between −B₁ and +B₁ rather than a single value. The "
        "zero-field polarization is A·J₀(2πνt) with ν = γµB₁/2π set by the field-distribution edge. At late "
        "times it resembles a damped cosine with a characteristic −45° phase shift, so a free-phase "
        "Oscillatory fit that insists on a phase near −45° is the usual hint to try this component. Compose "
        "with a relaxation component for additional damping; for commensurate order use "
        "Oscillatory/OscillatoryField instead."
    ),
    "OverhauserPowder": (
        "Use for a powder sample of an incommensurate, single-site magnet (a spin-density-wave state) "
        "whose field distribution runs down to zero. The powder average splits the polarization into a "
        "non-precessing ⅓ tail relaxing at λ_L and a precessing ⅔ fraction relaxing at λ_T, with frequency "
        "the upper edge of the Overhauser distribution and the order parameter to trend versus temperature. "
        "Prefer Bessel when the ⅓ tail is absent (a single crystal, or a signal already reduced to its "
        "precessing part). HelicalPowder reduces to this component when its lower cut-off reaches zero; "
        "OverhauserPowderCutoff does not, because its fixed-direction field never reverses sign. A Bessel-like "
        "line does not by itself prove incommensurate order — several commensurate sites, or disorder, can "
        "mimic it — so corroborate with the ordering wavevector from diffraction where possible."
    ),
    "OverhauserPowderCutoff": (
        "Use for a powder sample of a single-q structure in which the local field keeps one direction while its "
        "size is modulated between two non-zero cut-offs (a shifted Overhauser distribution); for a helical or "
        "cycloidal structure, where the field vector rotates, use HelicalPowder. frequency is the upper cut-off "
        "f_max (the order parameter) and ratio is r = B_min/B_max, a structural constant to share across a "
        "series; OverhauserPowderCentre fits the same lineshape by the centre f_av = f_max(1 + r)/2 and "
        "half-width delta_frequency = f_max(1 − r)/2 (back: f_max = f_av + delta_frequency, "
        "r = (f_av − delta_frequency)/(f_av + delta_frequency)). The polarization splits into a "
        "non-precessing ⅓ tail (λ_L) and a precessing ⅔ fraction (λ_T). The closed form is exact for the "
        "fixed-direction field; applied to a helix it is only a narrow-distribution approximation, exact as "
        "r → 1 and increasingly wrong as r → 0. A fit pinned at r = 0 says the lower cut-off has reached zero "
        "— compare with OverhauserPowder and HelicalPowder there. A Bessel-like line does "
        "not by itself prove single-q order; corroborate with the ordering wavevector from diffraction where "
        "possible."
    ),
    "OverhauserPowderCentre": (
        "Use for the same two-cut-off powder line as OverhauserPowderCutoff — a single-q structure whose "
        "local field keeps one direction while its size is modulated — when fitting the two edges as independent "
        "numbers or comparing with literature written this way: frequency is the centre f_av and "
        "delta_frequency the half-width Δf, so f_max = f_av + Δf, f_min = f_av − Δf and r = f_min/f_max "
        "(back: f_av = f_max(1 + r)/2, Δf = f_max(1 − r)/2). The polarization splits into a non-precessing ⅓ "
        "tail (λ_L) and a precessing ⅔ fraction (λ_T). Δf ≤ f_av is not enforced: a fit that wants Δf > f_av "
        "is telling you B_min has reached zero — compare with OverhauserPowder and HelicalPowder there. For a "
        "helical or cycloidal structure use HelicalPowder: this closed form only approximates it, exactly as "
        "Δf → 0. A Bessel-like line does not by "
        "itself prove single-q order; corroborate with the ordering wavevector from diffraction where "
        "possible."
    ),
    "HelicalPowder": (
        "Use for a powder sample of a helical, cycloidal or other single-q magnetic structure, where the "
        "local field at the muon rotates on an ellipse between the cut-offs B_min and B_max. frequency is the "
        "upper cut-off f_max (the order parameter) and ratio is r = B_min/B_max, a structural constant to "
        "share across a series. The precessing line is the exact transform of the elliptical field "
        "distribution, evaluated numerically; the polarization splits into a non-precessing ⅓ tail (λ_L) and "
        "a precessing ⅔ fraction (λ_T). phase starts fixed at 0: in zero field every muon starts in phase, "
        "so a fit that needs a phase usually points to a time-zero offset or a missing component rather than "
        "to the lineshape. At r = 0 the line is OverhauserPowder's J₀; for a local field of fixed direction "
        "whose size is modulated between two cut-offs use OverhauserPowderCutoff, whose closed form is exact "
        "for that geometry. A Bessel-like line does not by itself prove single-q order; corroborate with the "
        "ordering wavevector from diffraction where possible."
    ),
    "HelicalCrystal": (
        "Use for a single crystal of a helical, cycloidal or other single-q magnet, with the same elliptical "
        "field distribution as HelicalPowder but the powder ⅓/⅔ split replaced by the orientation of the "
        "initial muon polarization: theta_h is its angle to the normal of the plane the field rotates in and "
        "phi_h the in-plane angle of its projection from the B_max axis. Fields parallel to the polarization "
        "do not precess, so the orientation reshapes the line as well as setting the non-precessing fraction "
        "(a² + c² r)/(1 + r), with a and c the polarization's components along the B_max and B_min axes; with "
        "the polarization along the B_max axis the upper cut-off drops out of the oscillation. Take theta_h "
        "and phi_h from the known structure and crystal mounting and hold them fixed where possible. "
        "Symmetry-inequivalent muon sites or magnetic domains see differently oriented ellipses: use one "
        "component per inequivalent set. The weights assume the detector axis lies along the initial "
        "polarization. theta_h = 54.7356° with phi_h = 45° reproduces the HelicalPowder split."
    ),
    "VortexLattice": (
        "Use for transverse-field precession in the mixed state of a type-II superconductor, where the muon "
        "samples the inhomogeneous field of the flux-line lattice. The line is non-Gaussian — a sharp "
        "low-field cutoff, a most-probable field below the mean, and a long tail to high field near the "
        "vortex cores. A Gaussian fit can give a window-dependent width for this skewed distribution. "
        "This component fits an explicit modified-London approximation with a Gaussian core cutoff, "
        "rescaled to Brandt's second moment. That width agreement does not validate the full lineshape. "
        "Multiply by a Gaussian for nuclear dipolar broadening and add a "
        "background Oscillatory + Constant for muons stopping outside the sample."
    ),
    "VortexLatticePowder": (
        "Use for a polycrystalline type-II superconductor in the mixed state: the same skewed modified-London "
        "vortex-lattice approximation as VortexLattice, substituting 3^(1/4) λ_ab. This is a width conversion "
        "in the highly anisotropic London limit, not an orientation average of the full powder lineshape. "
        "Multiply by a Gaussian for the nuclear background and "
        "add an Oscillatory + Constant for the sample-holder signal."
    ),
    "MuoniumTF": (
        "Use for transverse-field muonium (Mu⁰): the four hyperfine transitions about the applied field, "
        "parameterized by field B and the hyperfine coupling A_hf. In the shallow-donor (small A_hf) limit it "
        "reduces to two satellites straddling the diamagnetic line with separation A_hf, so A_hf can be read "
        "off directly. Compose with a relaxation component for damping, and add a separate OscillatoryField "
        "for the central diamagnetic line."
    ),
    "MuoniumLowTF": (
        "Low-field approximation to transverse-field muonium: the two dominant intratriplet Mu⁰ frequencies. "
        "Use when only the two low-frequency lines are resolved (νB ≪ A_hf); otherwise prefer MuoniumTF. "
        "At zero phase this selected pair starts at A/2; the ideal full signal includes the omitted transitions."
    ),
    "MuoniumZF": (
        "Use for zero-field muonium with an axially anisotropic hyperfine interaction: three lines at "
        "ν₁ = A_hf − D, ν₂ = A_hf + D/2 and ν₃ = 3D/2, set by the isotropic coupling A_hf and anisotropy D, "
        "with an optional Lorentzian cutoff f_cut suppressing lines beyond the spectrometer bandwidth. There "
        "is no applied field, so no central diamagnetic line. At zero phase without filtering the three-line "
        "component starts at 5A/6; adding a further constant A/6 gives the ideal static powder polarization "
        "for tensor (A_hf − D, A_hf − D, A_hf + 2D). The same tensor uses twice this D in MuoniumHighTFAniso. "
        "The cutoff is an empirical bandwidth model; the full-polarization identity excludes filtering."
    ),
    "MuoniumHighTF": (
        "Use for transverse-field muonium at high field, B well above B₀ = 2π A_hf/(γe + γµ) (≈ 1585 G for "
        "vacuum muonium), where only the two muon-spin-flip transitions ν₁₂ and ν₃₄ carry appreciable "
        "amplitude. Their signed frequencies sum to the hyperfine constant, ν₁₂ + ν₃₄ = A_hf (so the "
        "unsigned line positions satisfy |ν₁₂| + |ν₃₄| = A_hf below the ν₁₂ zero-crossing and "
        "|ν₃₄| − |ν₁₂| = A_hf above it), measuring A_hf directly even when neither line is individually "
        "assigned. Both lines are given equal weight (the high-field limit); at lower fields, where the "
        "transition amplitudes differ and the other two transitions matter, use MuoniumTF. The frequencies "
        "are computed from the exact Breit–Rabi levels."
    ),
    "MuoniumHighTFAniso": (
        "Use for high transverse-field muonium with an axially anisotropic hyperfine interaction — "
        "bond-centred muonium in semiconductors or muoniated radicals — measured on a polycrystalline or "
        "powder sample. The hyperfine tensor is written as an isotropic part A_hf plus an axial part D; each "
        "crystallite has tensor principal values (A_hf − D/2, A_hf − D/2, A_hf + D). The exact Hamiltonian "
        "frequencies are powder averaged, retaining only two lines with equal high-field weights. This is "
        "not the full polarization at arbitrary field, and finite orientation sampling limits large |Dt|. D = 0 "
        "reduces exactly to MuoniumHighTF. For single crystals fit the orientation-dependent lines directly "
        "with MuoniumTF or Oscillatory components instead."
    ),
    "MuoniumLFRelax": (
        "Use for an intratriplet approximation to muonium T₁ relaxation from fluctuating nuclear hyperfine "
        "fields, as in muonium self diffusion. The envelope rate is λ = δ_ex²·τ_c/[1 + (2πν₁₂τ_c)²], with "
        "ν₁₂ from the exact Breit–Rabi levels and δ_ex an angular-rate amplitude in µs⁻¹. It retains the "
        "dominant low-frequency transition; it is not a general electron spin-exchange model. A separate "
        "repolarization amplitude multiplies the decay in the measured polarization; this component does "
        "not calculate it or apply an extra (1 − δ) rate factor. Hold A_hf fixed where independently known."
    ),
    "StretchedExponential": (
        "Use for distributed relaxation-rate environments where a single exponential is insufficient — spin "
        "glasses near freezing, dilute or disordered magnets, and other hosts with broad rate distributions. "
        "For 0 < β ≤ 1 the shape admits a positive mixture of exponential rates. For β > 1 it is a "
        "compressed envelope, including a Gaussian at β = 2, without that rate-mixture interpretation. "
        "A fitted exponent alone does not identify a microscopic mechanism."
    ),
    "RischKehr": (
        "Use when the muon (or muonium) polarization is relaxed by a spin carrier diffusing in one dimension, "
        "such as a polaron moving along a conducting-polymer chain or an excitation confined to a structural "
        "channel. The 1D random walk keeps returning the carrier to the muon, giving "
        "G(t) = e^(Γt)·erfc(√(Γt)) with a characteristic (πΓt)^(−1/2) long-time tail in place of an "
        "exponential. A stretched-exponential fit returning β near ½ at early times is the usual hint; prefer "
        "this function when 1D transport is physically motivated. A microscopic interpretation of Γ also "
        "requires hyperfine, electron-spin-flip and field assumptions; the curve alone does not establish "
        "1D transport. Γ is a non-negative rate in µs⁻¹."
    ),
    "StaticGKT_ZF": (
        "Use for a static isotropic Gaussian field distribution in zero field. Δ is γµ times the "
        "standard deviation of one Cartesian field component. The early-time form is 1−Δ²t², matching "
        "Gaussian at σ = Δ. The dip and ⅓ tail are consistent with quasistatic fields; a relaxing tail "
        "can indicate dynamics or another relaxation channel. The ⅓ is the angular average "
        "⟨cos²θ⟩ for isotropic fields, not a subset of exactly parallel spins."
    ),
    "LongitudinalFieldKT": (
        "Use for a static isotropic Gaussian field distribution with an applied longitudinal field Bₗ. Δ "
        "is the per-component angular-field width in µs⁻¹; Bₗ is in Gauss. The zero-field limit is "
        "StaticGKT_ZF. Recovery when γµBₗ ≫ Δ is consistent with static fields, but slow fluctuations (ν "
        "≪ Δ) can also decouple. Persistent relaxation can indicate dynamics; consider DynamicGaussianKT "
        "or Keren within their applicable regimes."
    ),
    "DynamicGaussianKT": (
        "Use when a dense (Gaussian) static local-field distribution of width Δ is partially averaged by "
        "fluctuations at rate ν, such as muon hopping or thermally fluctuating moments. It is the "
        "strong-collision generalization of the static Gaussian Kubo–Toyabe: ν → 0 recovers the static "
        "function (with its ⅓ tail in zero field), while ν ≫ Δ gives motional narrowing toward exponential "
        "decay with rate 2Δ²/ν. Set Bₗ for longitudinal-field decoupling studies. This is the standard model "
        "for extracting a hop/fluctuation rate and its activation energy in metals and ionic conductors. "
        "Computed from the strong-collision renewal equation at the requested rate. The normalized "
        "numerical target is 1e-5 on the independently tested domains in the Kubo-Toyabe user guide."
    ),
    "DynamicLorentzianKT": (
        "Use instead of the Gaussian dynamic KT when the local-field distribution is Lorentzian rather than "
        "Gaussian, i.e. for dilute or randomly diluted moments (spin glasses, dilute-spin systems), with "
        "half-width aₗ fluctuating at rate ν. ν → 0 recovers the static Lorentzian Kubo–Toyabe. Zero field is "
        "exact (analytic); finite fields use the same strong-collision renewal model without freezing ν. "
        "The normalized numerical target is 1e-5 on the independently tested domains in the "
        "Kubo-Toyabe user guide."
    ),
    "Keren": (
        "Use as the analytic longitudinal-field dynamic Gaussian relaxation function: an accurate "
        "strong-collision result in the fast/intermediate fluctuation regime (ν ≳ Δ) that avoids the "
        "numerical convolution of the full dynamic Kubo–Toyabe. It is the standard model for "
        "longitudinal-field decoupling analyses (e.g. ionic diffusion); its zero-field exponent is twice "
        "the transverse-field Abragam exponent. Prefer the full DynamicGaussianKT when fluctuations are slow (ν ≲ Δ) or the static ⅓ "
        "tail matters."
    ),
    "Abragam": (
        "Use for the transverse-field Gaussian-to-exponential crossover as the fluctuation rate ν rises. "
        "The static limit is exp(−Δ²t²/2), equal to Gaussian at σ = Δ/√2; Δ is the per-component "
        "angular-field width. At ν ≫ Δ the envelope approaches exp(−(Δ²/ν)t). This describes the "
        "Gaussian-to-Lorentzian line-shape change associated with diffusion."
    ),
    "GaussianBroadenedKT": (
        "Use when a static Kubo–Toyabe fit is qualitatively right but the dip is too sharp and the ⅓-tail "
        "recovery too pronounced — the signature of a distribution of static widths Δ across muon sites, as "
        "in structurally disordered hosts, dilute magnetic alloys, or systems with several inequivalent "
        "sites. The component averages the static (longitudinal-field) Gaussian Kubo–Toyabe over a Gaussian "
        "distribution of Δ with fractional standard deviation w_Δ (WiMDA's 'Gau broad KT', whose 'rel width' "
        "equals w_Δ·√2); w_Δ = 0 reduces exactly to LongitudinalFieldKT. Beware: broadening and dynamics both "
        "fill in the dip and are difficult to distinguish from a single spectrum — vary temperature or field "
        "before trusting either."
    ),
    "Constant": (
        "Use for a time-independent background term from non-relaxing or spectrometer-background "
        "contributions, such as muons stopping in silver sample holders or cryostat tails. It is typically "
        "included additively with relaxing or oscillating components."
    ),
    "MuF": (
        "Use for muon–fluorine stopping states in which the muon is strongly coupled to one dominant ¹⁹F "
        "nucleus, giving the characteristic three-frequency oscillation of an entangled two-spin µ–F pair. "
        "This is the appropriate starting model for fluorine-containing molecular materials where a symmetric "
        "site between two fluorines is not favored. It should not be used when the data clearly require two "
        "comparable fluorine couplings (use FmuF_Linear or FmuF_General) or an additional nearby spin such as "
        "a proton."
    ),
    "FmuF_Linear": (
        "Use for the classic linear F–µ–F centre found in simple ionic fluorides (LiF, NaF, CaF₂, BaF₂ and "
        "similar), where the muon sits midway between two equivalent fluorines and the zero-field "
        "polarization follows the analytical collinear three-spin form. It is the natural model whenever a "
        "nearly symmetric two-fluorine site is expected. It is not the right model for bent or asymmetric "
        "geometries, because the closed form assumes equal µ–F distances and a collinear powder-averaged "
        "geometry."
    ),
    "FmuF_General": (
        "Use for distorted or asymmetric F–µ–F stopping states where the muon couples to two fluorines with "
        "inequivalent distances and/or a bent bond angle, as found in some molecular magnets where the linear "
        "model is too restrictive. The implementation still assumes only three coupled spins (F–µ–F); it is "
        "therefore not intended for situations that require an additional nearby nucleus, such as the proton "
        "in HF₂⁻ (and for a third fluorine, use FmuF_Triangle)."
    ),
    "DynamicFmuF": (
        "Use when an F–µ–F signal that is clear at low temperature progressively damps and loses its "
        "oscillations on warming, because the muon hops away from the F–µ–F site or the coupling fluctuates: "
        "the static collinear F–µ–F polarization is dynamicized by the strong-collision model with "
        "fluctuation rate ν. ν = 0 recovers FmuF_Linear exactly; large ν gives motional narrowing toward "
        "exp(−2ω_d²t/ν). Assumes the equal-distance collinear geometry of FmuF_Linear and independent "
        "Poisson resets erasing correlations. A fitted reset rate is not automatically a microscopic "
        "diffusion or irreversible escape rate."
    ),
    "FmuF_Triangle": (
        "Use for fluorides where the muon couples to the two nearest fluorines of an F–µ–F centre and a "
        "non-negligible third fluorine, as established by second-neighbour analyses of ionic fluorides. The "
        "collinear F–µ–F pair sits at r_µF and the third fluorine at distance r₃, at angle φ₃ to the F–µ–F "
        "axis; the 16-dimensional four-spin problem is solved exactly with all µ–F and F–F dipolar couplings "
        "and a full powder average. As r₃ → ∞ it approaches the collinear limit of FmuF_General (FmuF_Linear "
        "plus the F–F coupling). Unlike WiMDA's 'F-u-F-F' function it includes the F–F couplings and a proper "
        "powder average, so fitted distances are not directly comparable with WiMDA results. Evaluation is "
        "cached per geometry; fits are slower than the analytic F–µ–F components."
    ),
    "DipolarPairField": (
        "Use for a muon dipolar-coupled to a single spin-½ nucleus when it is preferable to fit the dipolar "
        "field at the muon directly rather than assume a nucleus and distance: ω_d = γµB_dip. The zero-field "
        "polycrystalline polarization is the entangled two-spin form, ⅙[1 + e^(−λ_T·t)(2cos(ω_d t/2) + "
        "cos(ω_d t) + 2cos(3ω_d t/2))]. The transverse damping λ_T applies only to the oscillating 5/6 part, "
        "modelling weaker couplings to more distant nuclei, while the non-oscillating ⅙ component is "
        "preserved. Use MuF (fluorine), ProtonDipole, or ElectronDipole to parameterize by distance instead."
    ),
    "ProtonDipole": (
        "Use for muon stopping sites adjacent to a single dominant proton — hydroxyl groups, hydrides, or "
        "water of crystallization — where the zero-field signal shows the characteristic two-spin beat "
        "pattern. Identical physics to MuF but with the proton gyromagnetic ratio: the fitted r_µH is the "
        "muon–proton distance through the r⁻³ dipolar coupling. The transverse damping λ_T acts on the "
        "oscillating part only, absorbing weaker couplings to more distant nuclei. "
        f"Although γ_p/(2π) ≈ {PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T:.3f} MHz/T is "
        f"{_PROTON_OVER_FLUORINE_PCT:.1f}% larger than ¹⁹F "
        f"({FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T:.3f} MHz/T), typical µ–H distances in hydrates "
        "and hydroxides are longer than in F–µ–F centres (scaling as r⁻³) and lack the collinear three-spin "
        "√3 enhancement, so resolvable oscillations require a close, well-defined µ–H pair."
    ),
    "ElectronDipole": (
        "Use for a muon coupled by the dipolar interaction to a single localized electronic moment at "
        "distance r_µe in zero field — for example a dilute paramagnetic defect or rare-earth ion adjacent to "
        "the muon site — when the moment is static on the muon timescale. Same two-spin form as the nuclear "
        "pairs but with the electron gyromagnetic ratio, so frequencies are about three orders of magnitude "
        "higher at the same distance and r_µe of several Å still gives MHz-scale oscillations. Not "
        "appropriate for muonium (where the contact hyperfine dominates — use the Muonium components) or for "
        "dense magnets (use Oscillatory or Bessel with an internal field)."
    ),
    "GaussianPeak": (
        "Fit a Gaussian peak to the displayed real spectrum. Its full width at half maximum "
        "(FWHM) is measured in MHz. "
        "For an isolated, correctly phased absorptive line with an effectively infinite record, "
        "e^(−(σt)²) gives FWHM = 2σ√(ln2)/π, using Gaussian's time-domain σ convention. "
        "The fitted width describes the processed peak; this function does not automatically "
        "convolve with or remove the time window, apodization, or instrument response. Modulus, "
        "power, and MaxEnt spectra need not obey the ideal rate conversion. Peak heights are in "
        "displayed arbitrary units; ν₀ and FWHM convert to field equivalents through γµ/(2π)."
    ),
    "LorentzianPeak": (
        "Fit a Lorentzian peak to the displayed real spectrum. Its full width at half maximum "
        "(FWHM) is measured in MHz. "
        "For an isolated, correctly phased absorptive line with an effectively infinite record, "
        "e^(−λt) gives FWHM = λ/π. The fitted width describes the processed peak; this function "
        "does not automatically convolve with or remove the time window, apodization, or instrument "
        "response. Modulus, power, and MaxEnt spectra need not obey the ideal rate conversion. "
        "Use a sufficiently broad fit window to constrain the heavy tails. Overlap, processing, "
        "or another field distribution can change the shape; extra peaks alone do not identify sites."
    ),
    "ConstantBackground": (
        "Use for the flat spectral baseline present in essentially every displayed Fourier spectrum, arising "
        "from white noise in the time-domain data and the flat part of any apodization pedestal. Include it "
        "additively in every frequency-domain model unless the baseline has already been subtracted; leaving "
        "it out biases peak heights and widths upward."
    ),
    "LinearBackground": (
        "Use instead of ConstantBackground when the baseline visibly slopes across the fit window — typically "
        "the shoulder of an intense line outside the window or low-frequency leakage from a non-zero mean. "
        "The slope is strongly correlated with the peak parameters in narrow windows, so prefer the constant "
        "form unless the slope is clearly resolved."
    ),
    "DipolarSpinJ": (
        "Use for zero-field precession of a muon coupled to one nucleus of spin J > ½ with both dipolar and "
        "quadrupolar interactions — e.g. µ⁺–⁶³Cu (J = 3/2) or µ⁺–⁹³Nb (J = 9/2) pairs, where the electric "
        "field gradient produced by the muon itself quadrupole-splits the neighbouring nucleus. Implements "
        "the closed-form polycrystalline eigen-solution with dipolar coupling f_dip, quadrupolar splitting "
        "f_quad (sign-sensitive), and nuclear spin J, which should be held fixed at the known value. For "
        "J = ½ it reduces to the two-spin pair (quadrupole inactive). For more than one strongly coupled "
        "nucleus use the F–µ–F family or a dedicated multi-spin model."
    ),
}

_BLUNDELL_INTRO_REFERENCE = (
    "S. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt, "
    "Muon Spectroscopy: An Introduction (Oxford University Press, Oxford, 2022)."
)
_HAYANO_1979_REFERENCE = (
    "R. S. Hayano, Y. J. Uemura, J. Imazato, N. Nishida, T. Yamazaki, and R. Kubo, "
    "Phys. Rev. B 20, 850 (1979)."
)
_PRATT_2023_REFERENCE = "F. L. Pratt et al., J. Phys.: Conf. Ser. 2462, 012038 (2023)."
_FMUF_BASE_REFERENCES: tuple[str, ...] = (
    "J. H. Brewer et al., Phys. Rev. B 33, 7813 (1986).",
    "T. Lancaster et al., Phys. Rev. Lett. 99, 267601 (2007).",
    "J. S. Möller, D. Ceresoli, T. Lancaster, N. Marzari, and S. J. Blundell, "
    "Phys. Rev. B 87, 121108(R) (2013).",
)
_DIPOLAR_PAIR_REFERENCES: tuple[str, ...] = (
    "P. F. Meier, Hyperfine Interact. 18, 427 (1984).",
    _BLUNDELL_INTRO_REFERENCE,
)
_BALLISTIC_LF_REFERENCES: tuple[str, ...] = (
    _PRATT_2023_REFERENCE,
    "B. M. Huddart et al., Phys. Rev. B 103, L060405 (2021).",
)

#: APS-style literature references shown below the applicability text.
FIT_COMPONENT_REFERENCES: dict[str, tuple[str, ...]] = {
    "StretchedExponential": (
        "Y. J. Uemura, T. Yamazaki, D. R. Harshman, M. Senba, and E. J. Ansaldo, "
        "Phys. Rev. B 31, 546 (1985).",
        "I. A. Campbell et al., Phys. Rev. Lett. 72, 1291 (1994).",
    ),
    "RischKehr": (
        "R. Risch and K. W. Kehr, Phys. Rev. B 46, 5246 (1992).",
        "M. T. F. Telling and S. H. Kilcoyne, J. Phys.: Condens. Matter 19, 026221 (2007).",
    ),
    "Bessel": (
        "A. W. Overhauser, Phys. Rev. 128, 1437 (1962).",
        "L. P. Le et al., Phys. Rev. B 48, 7284 (1993).",
    ),
    "OverhauserPowder": (
        "A. W. Overhauser, Phys. Rev. 128, 1437 (1962).",
        "A. T. Savici et al., Phys. Rev. B 66, 014524 (2002).",
        "L. P. Le et al., Phys. Rev. B 48, 7284 (1993).",
        "P. Dalmas de Réotier, A. Yaouanc, and A. Maisuradze, J. Phys.: Conf. Ser. 551, 012005 (2014).",
    ),
    "OverhauserPowderCutoff": (
        "A. Amato et al., Phys. Rev. B 89, 184425 (2014).",
        "P. Dalmas de Réotier et al., Phys. Rev. B 93, 144419 (2016).",
        "P. Dalmas de Réotier, A. Yaouanc, and A. Maisuradze, J. Phys.: Conf. Ser. 551, 012005 (2014).",
    ),
    "OverhauserPowderCentre": (
        "A. Amato et al., Phys. Rev. B 89, 184425 (2014).",
        "P. Dalmas de Réotier et al., Phys. Rev. B 93, 144419 (2016).",
        "P. Dalmas de Réotier, A. Yaouanc, and A. Maisuradze, J. Phys.: Conf. Ser. 551, 012005 (2014).",
    ),
    "HelicalPowder": (
        "A. Amato et al., Phys. Rev. B 89, 184425 (2014).",
        "A. Yaouanc and P. Dalmas de Réotier, Muon Spin Rotation, Relaxation, and Resonance "
        "(Oxford University Press, Oxford, 2011).",
    ),
    "HelicalCrystal": (
        "A. Amato et al., Phys. Rev. B 89, 184425 (2014).",
        "A. Yaouanc and P. Dalmas de Réotier, Muon Spin Rotation, Relaxation, and Resonance "
        "(Oxford University Press, Oxford, 2011).",
    ),
    "VortexLattice": (
        "R. Kadono et al., Phys. Rev. B 76, 094501 (2007).",
        "J. A. T. Barker et al., Phys. Rev. B 98, 104506 (2018).",
        "E. H. Brandt, Phys. Rev. B 68, 054506 (2003).",
        "J. E. Sonier, J. H. Brewer, and R. F. Kiefl, Rev. Mod. Phys. 72, 769 (2000).",
    ),
    "VortexLatticePowder": (
        "R. Kadono et al., Phys. Rev. B 76, 094501 (2007).",
        "J. A. T. Barker et al., Phys. Rev. B 98, 104506 (2018).",
        "E. H. Brandt, Phys. Rev. B 68, 054506 (2003).",
        "F. L. Pratt et al., Phys. Rev. B 79, 052508 (2009).",
    ),
    "StaticGKT_ZF": (
        "R. Kubo and T. Toyabe, in Magnetic Resonance and Relaxation, "
        "edited by R. Blinc (North-Holland, Amsterdam, 1967), p. 810.",
        _HAYANO_1979_REFERENCE,
    ),
    "LongitudinalFieldKT": (_HAYANO_1979_REFERENCE,),
    "DynamicGaussianKT": (_HAYANO_1979_REFERENCE,),
    "DynamicLorentzianKT": (
        "Y. J. Uemura, T. Yamazaki, D. R. Harshman, M. Senba, and E. J. Ansaldo, "
        "Phys. Rev. B 31, 546 (1985).",
    ),
    "Keren": ("A. Keren, Phys. Rev. B 50, 10039 (1994).",),
    "Abragam": (
        "A. Abragam, The Principles of Nuclear Magnetism (Clarendon Press, Oxford, 1961).",
    ),
    "GaussianBroadenedKT": ("D. R. Noakes and G. M. Kalvius, Phys. Rev. B 56, 2352 (1997).",),
    "MuoniumTF": ("B. D. Patterson, Rev. Mod. Phys. 60, 69 (1988).",),
    "MuoniumLowTF": ("B. D. Patterson, Rev. Mod. Phys. 60, 69 (1988).",),
    "MuoniumZF": ("B. D. Patterson, Rev. Mod. Phys. 60, 69 (1988).",),
    "MuoniumHighTF": ("B. D. Patterson, Rev. Mod. Phys. 60, 69 (1988).",),
    "MuoniumHighTFAniso": (
        "B. D. Patterson, Rev. Mod. Phys. 60, 69 (1988).",
        "E. Roduner and H. Fischer, Chem. Phys. 54, 261 (1981).",
    ),
    "MuoniumLFRelax": (
        "R. F. Kiefl et al., Phys. Rev. Lett. 62, 792 (1989).",
        "R. Kadono et al., Phys. Rev. Lett. 64, 665 (1990).",
        "R. Kadono and T. U. Ito, J. Phys. Soc. Jpn. 94, 064601 (2025).",
    ),
    "MuF": ("T. Lancaster et al., Phys. Rev. Lett. 99, 267601 (2007).",),
    "FmuF_Linear": _FMUF_BASE_REFERENCES,
    "FmuF_General": _FMUF_BASE_REFERENCES,
    "DynamicFmuF": _FMUF_BASE_REFERENCES + (_HAYANO_1979_REFERENCE,),
    "FmuF_Triangle": _FMUF_BASE_REFERENCES
    + ("J. M. Wilkinson and S. J. Blundell, Phys. Rev. Lett. 125, 087201 (2020).",),
    "DipolarPairField": _DIPOLAR_PAIR_REFERENCES,
    "ProtonDipole": _DIPOLAR_PAIR_REFERENCES,
    "ElectronDipole": _DIPOLAR_PAIR_REFERENCES,
    "DipolarSpinJ": (
        "P. F. Meier, Hyperfine Interact. 18, 427 (1984).",
        "M. Celio and P. F. Meier, Hyperfine Interact. 18, 435 (1984).",
        "O. Hartmann, Phys. Rev. Lett. 39, 832 (1977).",
    ),
}

PARAMETER_MODEL_REFERENCES: dict[str, tuple[str, ...]] = {
    "MuRepolarisation": (
        _BLUNDELL_INTRO_REFERENCE,
        "B. D. Patterson, Rev. Mod. Phys. 60, 69 (1988).",
    ),
    "Redfield": (
        "N. Bloembergen, E. M. Purcell, and R. V. Pound, Phys. Rev. 73, 679 (1948).",
        "A. Keren, Phys. Rev. B 50, 10039 (1994), Eq. (5).",
    ),
    "GaussianLCR": ("S. R. Kreitzman et al., Phys. Rev. Lett. 56, 181 (1986).",),
    "LorentzianLCR": ("S. R. Kreitzman et al., Phys. Rev. Lett. 56, 181 (1986).",),
    "LorentzianLCRPair": ("S. R. Kreitzman et al., Phys. Rev. Lett. 56, 181 (1986).",),
    "DiffusionLF_1D": (_PRATT_2023_REFERENCE,),
    "DiffusionLF_2D": (
        _PRATT_2023_REFERENCE,
        "F. L. Pratt, F. Lang, W. Steinhardt, S. Haravifard, and S. J. Blundell, "
        "Phys. Rev. B 106, L060401 (2022).",
        "H. C. H. Wu et al., Phys. Rev. Lett. 135, 046704 (2025).",
    ),
    "DiffusionLF_3D": (_PRATT_2023_REFERENCE,),
    "BallisticLF_1D": _BALLISTIC_LF_REFERENCES,
    "BallisticLF_2D": _BALLISTIC_LF_REFERENCES,
    "BallisticLF_3D": _BALLISTIC_LF_REFERENCES,
    "RFResonanceMuP": (
        "I. McKenzie, R. Scheuermann, S. P. Cottrell, J. S. Lord, and I. M. Tucker, "
        "J. Phys. Chem. B 117, 13614 (2013).",
        "E. Roduner, The Positive Muon as a Probe in Free Radical Chemistry, "
        "Lecture Notes in Chemistry Vol. 49 (Springer, Berlin, 1988).",
    ),
}

# All SC_* parameter models share the penetration-depth methodology references;
# the d-wave/interpolation family additionally cites Carrington and Manzano.
_SC_BASE_REFERENCES: tuple[str, ...] = (
    "R. Prozorov and R. W. Giannetta, Supercond. Sci. Technol. 19, R41 (2006).",
)
_SC_CM_REFERENCES: tuple[str, ...] = _SC_BASE_REFERENCES + (
    "A. Carrington and F. Manzano, Physica C 385, 205 (2003).",
)
for _sc_name in (
    "SC_SWave",
    "SC_AnisotropicS_Cos4",
    "SC_SPlusG",
    "SC_PWaveAxial",
    "SC_ExtendedS",
    "SC_AlphaModel",
    "SC_TwoGap_SS",
    "SC_SWave_Q",
    "SC_SPlusG_Q",
):
    PARAMETER_MODEL_REFERENCES[_sc_name] = _SC_BASE_REFERENCES
for _sc_name in ("SC_DWave", "SC_NonmonotonicD", "SC_TwoGap_SD", "SC_DWave_Q"):
    PARAMETER_MODEL_REFERENCES[_sc_name] = _SC_CM_REFERENCES


for _sc_name in ("SC_Brandt_VortexLattice", "SC_Brandt_VortexLattice_Powder"):
    PARAMETER_MODEL_APPLICABILITY[_sc_name] = (
        "Use for the vortex-lattice field width in the type-II mixed state. "
        "σ is the second-moment width γ_μ⟨ΔB²⟩^½, for exp(−σ²t²/2). "
        "Multiply a Gaussian-component σ by √2 before fitting."
    )
    PARAMETER_MODEL_REFERENCES[_sc_name] = (
        "E. H. Brandt, Phys. Rev. B 37, 2349 (1988).",
        "E. H. Brandt, Phys. Rev. B 68, 054506 (2003).",
        "F. L. Pratt et al., Phys. Rev. B 79, 052508 (2009).",
    )


_GENERIC_APPLICABILITY = (
    "Use this component when its mathematical form matches the expected physics "
    "and the fit remains stable across your selected data range."
)


def get_component_applicability(component_name: str, kind: str | None = None) -> str:
    """Return physical-applicability text for a known component name.

    ``kind`` disambiguates names registered both as a fit component and as a
    parameter-trend model (currently ``Constant``): pass ``"fit"`` or
    ``"parameter_model"`` so the caller's registry wins.  Without ``kind`` the
    parameter-model dictionary is consulted first (historical behaviour).
    """
    if kind == "fit":
        return FIT_COMPONENT_APPLICABILITY.get(component_name, _GENERIC_APPLICABILITY)
    if kind == "parameter_model":
        return PARAMETER_MODEL_APPLICABILITY.get(component_name, _GENERIC_APPLICABILITY)
    if component_name in PARAMETER_MODEL_APPLICABILITY:
        return PARAMETER_MODEL_APPLICABILITY[component_name]
    if component_name in FIT_COMPONENT_APPLICABILITY:
        return FIT_COMPONENT_APPLICABILITY[component_name]
    return _GENERIC_APPLICABILITY


def get_component_references(component_name: str, kind: str | None = None) -> tuple[str, ...]:
    """Return the APS-style reference list for a component (may be empty).

    ``kind`` behaves as in :func:`get_component_applicability`.
    """
    if kind == "fit":
        return FIT_COMPONENT_REFERENCES.get(component_name, ())
    if kind == "parameter_model":
        return PARAMETER_MODEL_REFERENCES.get(component_name, ())
    if component_name in FIT_COMPONENT_REFERENCES:
        return FIT_COMPONENT_REFERENCES[component_name]
    return PARAMETER_MODEL_REFERENCES.get(component_name, ())


def register_component_documentation(
    component_name: str,
    *,
    kind: str,
    applicability: str = "",
    references: tuple[str, ...] = (),
) -> None:
    """Insert documentation for a facade-registered user component.

    ``kind`` is ``"fit"`` or ``"parameter_model"`` (the same registry kinds the
    lookup functions disambiguate by). Empty values are not inserted, so the
    lookups fall back to the generic placeholder text — acceptable for user
    components, which the docs-enforcement tests exempt by their ``user`` flag.
    """
    if kind == "fit":
        applicability_dict, references_dict = (
            FIT_COMPONENT_APPLICABILITY,
            FIT_COMPONENT_REFERENCES,
        )
    elif kind == "parameter_model":
        applicability_dict, references_dict = (
            PARAMETER_MODEL_APPLICABILITY,
            PARAMETER_MODEL_REFERENCES,
        )
    else:
        raise ValueError(f"Unknown documentation kind {kind!r}")
    if applicability:
        applicability_dict[component_name] = str(applicability)
    if references:
        references_dict[component_name] = tuple(str(ref) for ref in references)
