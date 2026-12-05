"""Verify documented Python snippets execute cleanly on percent-scale synthetic data."""

from __future__ import annotations

import inspect
import io
import warnings
from contextlib import redirect_stdout
from itertools import takewhile
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting import CompositeModel, FitEngine, Parameter, ParameterSet
from asymmetry.core.fitting.engine import (
    AsymmetryScaleWarning,
    FixedFrequencyFieldMismatchWarning,
)
from asymmetry.core.fitting.grouped_time_domain import (
    GROUP_NUISANCE_PARAMS,
    build_grouped_time_domain_groups,
    fit_grouped_time_domain,
    validate_grouped_model_contract,
)
from asymmetry.core.fitting.likelihood import FitInputError
from asymmetry.core.fitting.parameter_models import PARAMETER_MODEL_COMPONENTS
from asymmetry.core.fitting.parameters import get_param_info
from asymmetry.core.fourier.units import gauss_to_mhz
from asymmetry.core.utils.constants import MUON_LIFETIME_US

REPO_ROOT = Path(__file__).parents[2]


def _extract_rst_python_block(rel_path: str, anchor: str, *, occurrence: int = 1) -> str:
    """Extract the Nth ``.. code-block:: python`` following ``anchor`` in an RST file."""
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    _, after_anchor = text.split(anchor, 1)
    marker = ".. code-block:: python\n"
    parts = after_anchor.split(marker)
    assert len(parts) > occurrence, (
        f"Expected code-block #{occurrence} after {anchor!r} in {rel_path}"
    )
    block = parts[occurrence]
    body_lines = list(
        takewhile(
            lambda line: not line or line.startswith("   "),
            block.splitlines(),
        )
    )
    # Strip optional code-block directives like :name: before the blank line.
    while body_lines and body_lines[0].lstrip().startswith(":"):
        body_lines.pop(0)
    return dedent("\n".join(body_lines)).strip()


def _extract_docstring_literal_block(obj: object) -> str:
    """Extract the first ``::`` literal code block from ``obj``'s docstring."""
    doc = inspect.getdoc(obj)
    assert doc is not None
    _, after = doc.split("::\n", 1)
    lines = list(
        takewhile(
            lambda line: not line or line.startswith("    "),
            after.splitlines(),
        )
    )
    return dedent("\n".join(lines)).strip()


def _exec_snippet(
    code: str,
    namespace: dict[str, object] | None = None,
    *,
    stub_load: object | None = None,
) -> tuple[dict[str, object], list[warnings.WarningMessage], str]:
    """Execute a snippet, capturing warnings and stdout."""
    if stub_load is not None:
        code = "\n".join(
            line
            for line in code.splitlines()
            if line.strip() != "from asymmetry.core.io import load"
        )
    ns: dict[str, object] = {} if namespace is None else dict(namespace)
    if stub_load is not None:
        ns["load"] = stub_load
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, redirect_stdout(buf):
        warnings.simplefilter("always")
        exec(compile(code, "<docs-snippet>", "exec"), ns)
    return ns, caught, buf.getvalue()


def _synthetic_exp_dataset(
    *,
    a0: float = 22.0,
    rate: float = 0.5,
    baseline: float = 0.0,
    seed: int = 11,
    run_number: int = 1,
) -> MuonDataset:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.05, 10.0, 200)
    err = np.full_like(t, 0.25)
    asym = a0 * np.exp(-rate * t) + baseline + rng.normal(0.0, err)
    return MuonDataset(time=t, asymmetry=asym, error=err, metadata={"run_number": run_number})


def _synthetic_tf_dataset(
    *,
    field_gauss: float = 100.0,
    amp: float = 10.0,
    sigma: float = 0.8,
    phase: float = 0.1,
    bg: float = -15.0,
    seed: int = 17,
) -> MuonDataset:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.05, 6.0, 240)
    err = np.full_like(t, 0.2)
    freq = float(gauss_to_mhz(field_gauss)) * 0.995
    asym = amp * np.exp(-((sigma * t) ** 2)) * np.cos(2.0 * np.pi * freq * t + phase) + bg
    asym = asym + rng.normal(0.0, err)
    return MuonDataset(
        time=t,
        asymmetry=asym,
        error=err,
        metadata={"field": field_gauss, "run_number": 42},
    )


def _synthetic_grouped_tf_dataset(
    *,
    sigma: float = 0.25,
    frequency: float = 1.5,
    n0: float = 2500.0,
    amplitude: float = 0.22,
    background: float = 10.0,
    seed: int = 29,
) -> MuonDataset:
    """Create a 2-group raw-histogram TF dataset with known second-moment width ``sigma``."""
    rng = np.random.default_rng(seed)
    n_bins = 260
    resolution = 0.032
    t0_bin = 4
    good_start = 5
    good_end = n_bins - 5
    t = (np.arange(n_bins) - t0_bin) * resolution
    t_pos = np.maximum(t, 0.0)
    decay = np.exp(-t_pos / float(MUON_LIFETIME_US))
    envelope = np.exp(-0.5 * (sigma * t_pos) ** 2)

    histograms = []
    for phase in (0.0, np.pi / 2.0):
        pol = envelope * np.cos(2.0 * np.pi * frequency * t_pos + phase)
        expected = np.where(t >= 0.0, n0 * (1.0 + amplitude * pol) * decay + background, background)
        counts = rng.poisson(np.maximum(expected, 1.0)).astype(float)
        histograms.append(
            Histogram(
                counts=counts,
                bin_width=resolution,
                t0_bin=t0_bin,
                good_bin_start=good_start,
                good_bin_end=good_end,
            )
        )

    run = Run(
        run_number=101,
        histograms=histograms,
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "included_groups": {1: True, 2: True},
            "deadtime_correction": False,
        },
        metadata={"run_number": 101},
    )
    t_good = t[good_start : good_end + 1]
    return MuonDataset(
        time=t_good,
        asymmetry=np.zeros_like(t_good),
        error=np.ones_like(t_good),
        run=run,
        metadata={"run_number": 101},
    )


def _assert_no_scale_or_field_warnings(
    caught: list[warnings.WarningMessage],
    result_warnings: list[str] | None = None,
) -> None:
    bad = [
        w
        for w in caught
        if issubclass(w.category, (AsymmetryScaleWarning, FixedFrequencyFieldMismatchWarning))
    ]
    assert not bad, [str(w.message) for w in bad]
    if result_warnings is not None:
        assert not result_warnings, result_warnings


def test_fit_engine_docstring_example_converges_without_scale_warning():
    code = _extract_docstring_literal_block(FitEngine)
    ds = _synthetic_exp_dataset(a0=22.0, rate=0.5, baseline=0.0, seed=11)
    ns, caught, _ = _exec_snippet(code, {"dataset": ds})
    result = ns["result"]
    assert result.success, result.message
    assert result.parameters["A0"].value == pytest.approx(22.0, abs=0.5)
    assert result.parameters["Lambda"].value == pytest.approx(0.5, abs=0.03)
    _assert_no_scale_or_field_warnings(caught, result.warnings)


def test_cookbook_tf_floating_frequency_snippet_converges():
    code = _extract_rst_python_block("docs/reference/cookbook.rst", ".. _cookbook-tf-frequency:")
    ds = _synthetic_tf_dataset(field_gauss=100.0, amp=10.0, sigma=0.8, phase=0.1, bg=-15.0)
    ns, caught, _ = _exec_snippet(code, {"ds": ds})
    result = ns["result"]
    assert result.success, result.message
    assert result.parameters["A_1"].value == pytest.approx(10.0, abs=0.5)
    assert result.parameters["sigma"].value == pytest.approx(0.8, abs=0.05)
    assert result.parameters["A_bg"].value == pytest.approx(-15.0, abs=0.5)
    _assert_no_scale_or_field_warnings(caught, result.warnings)


def test_cookbook_grouped_tf_snippet_executes_and_recovers_sigma():
    code = _extract_rst_python_block(
        "docs/reference/cookbook.rst",
        "Accurate multi-group transverse-field σ",
    )
    ds = _synthetic_grouped_tf_dataset(sigma=0.25, frequency=1.5)
    ns, _, _ = _exec_snippet(code, stub_load=lambda *_args, **_kw: ds)
    result = ns["result"]
    assert result.success, result.message
    assert result.shared_parameters["sigma"].value == pytest.approx(0.25, abs=0.04)
    assert result.shared_parameters["frequency"].value == pytest.approx(1.5, abs=0.02)


def test_grouped_time_domain_poisson_and_gaussian_contract():
    ds = _synthetic_grouped_tf_dataset(sigma=0.25, frequency=1.5)
    model = CompositeModel.from_expression("Oscillatory * Gaussian")
    validate_grouped_model_contract(model, model_values={"A_1": 1.0}, fixed_params={"A_1"})

    def make_seed(groups):
        return {
            g.group_id: ParameterSet(
                [
                    Parameter("N0", 2500.0, min=0.0),
                    Parameter("background", 10.0),
                    Parameter("amplitude", 0.2, min=0.0),
                    Parameter("relative_phase", 0.0 if g.group_id == 1 else np.pi / 2.0),
                    Parameter("A_1", 1.0, fixed=True),
                    Parameter("phase", 0.0, fixed=True),
                    Parameter("frequency", 1.5, min=0.0),
                    Parameter("sigma", 0.2, min=0.0),
                ]
            )
            for g in groups
        }

    # Default lifetime_corrected=True works with Gaussian and is rejected by Poisson.
    lc_groups = build_grouped_time_domain_groups(ds, t_min=0.1, t_max=6.0)
    with pytest.raises(FitInputError):
        fit_grouped_time_domain(
            lc_groups,
            model.function,
            global_params=["frequency", "sigma"],
            local_params=list(GROUP_NUISANCE_PARAMS),
            initial_params=make_seed(lc_groups),
            cost="poisson",
        )
    gauss_res = fit_grouped_time_domain(
        lc_groups,
        model.function,
        global_params=["frequency", "sigma"],
        local_params=list(GROUP_NUISANCE_PARAMS),
        initial_params=make_seed(lc_groups),
        cost="gaussian",
    )
    assert gauss_res.success, gauss_res.message

    # lifetime_corrected=False works with default cost="poisson".
    raw_groups = build_grouped_time_domain_groups(
        ds, t_min=0.1, t_max=6.0, lifetime_corrected=False
    )
    poisson_res = fit_grouped_time_domain(
        raw_groups,
        model.function,
        global_params=["frequency", "sigma"],
        local_params=list(GROUP_NUISANCE_PARAMS),
        initial_params=make_seed(raw_groups),
    )
    assert poisson_res.success, poisson_res.message
    assert poisson_res.shared_parameters["frequency"].value == pytest.approx(1.5, abs=0.02)
    # Built-in Gaussian uses exp(-(sigma_G * t)^2), so sigma_G = sigma / sqrt(2).
    assert poisson_res.shared_parameters["sigma"].value == pytest.approx(
        0.25 / np.sqrt(2.0), abs=0.04
    )


def test_diffusion_ballistic_lf_snippet_executes():
    code = _extract_rst_python_block(
        "docs/reference/diffusion_ballistic_lf.rst",
        "Using these components",
    )
    ns, _, _ = _exec_snippet(code)
    assert ns["lam_diff"].shape == (60,)
    assert ns["lam_ball"].shape == (60,)
    assert np.all(np.isfinite(ns["lam_diff"]))
    assert np.all(np.isfinite(ns["lam_ball"]))
    assert ns["lam_diff"][0] > 0.0
    assert ns["lam_ball"][0] > 0.0
    for key in ("DiffusionLF_1D", "DiffusionLF_2D", "DiffusionLF_3D"):
        assert PARAMETER_MODEL_COMPONENTS[key].param_names == ["A", "D_2D", "D_perp"]


@pytest.mark.parametrize(
    ("rel_path", "anchor"),
    [
        ("docs/reference/cookbook.rst", "Asymmetry-domain global (shared-parameter) fit"),
        ("docs/reference/asymmetry_domain_global_fit.rst", "Basic usage"),
    ],
)
def test_fit_global_snippets_recover_percent_amplitudes(rel_path: str, anchor: str):
    code = _extract_rst_python_block(rel_path, anchor)
    datasets = [
        _synthetic_exp_dataset(a0=22.0, rate=0.45, seed=31, run_number=1),
        _synthetic_exp_dataset(a0=16.0, rate=0.45, seed=32, run_number=2),
    ]
    ns, caught, _ = _exec_snippet(code, {"datasets": datasets})
    result = ns["result"]
    assert result.success, result.message
    assert result.global_parameters["lambda"].value == pytest.approx(0.45, abs=0.03)
    assert result.dataset_results[0].parameters["amp"].value == pytest.approx(22.0, abs=0.6)
    assert result.dataset_results[1].parameters["amp"].value == pytest.approx(16.0, abs=0.6)
    _assert_no_scale_or_field_warnings(caught)


def test_asymmetry_global_keren_worked_example_recovers_percent_amplitudes():
    code = _extract_rst_python_block(
        "docs/reference/asymmetry_domain_global_fit.rst",
        "Worked example — Keren shared across fields",
    )
    keren_fn = CompositeModel.from_expression("Keren + Constant").to_model_definition().function
    rng = np.random.default_rng(41)
    t = np.linspace(0.05, 8.0, 120)
    err = np.full_like(t, 0.25)
    by_path = {}
    for idx, (b_l, path) in enumerate(
        [(5.0, "lf_5G.nxs"), (20.0, "lf_20G.nxs"), (100.0, "lf_100G.nxs")], start=1
    ):
        asym = keren_fn(t, A_1=22.0, Delta=0.30, nu=0.50, B_L=b_l, A_bg=1.5) + rng.normal(0.0, err)
        by_path[path] = MuonDataset(time=t, asymmetry=asym, error=err, metadata={"run_number": idx})

    ns, caught, _ = _exec_snippet(code, stub_load=lambda path: by_path[path])
    result = ns["result"]
    assert result.success, result.message
    assert result.global_parameters["Delta"].value == pytest.approx(0.30, abs=0.05)
    assert result.global_parameters["nu"].value == pytest.approx(0.50, abs=0.12)
    for b_l in (5.0, 20.0):
        assert result.dataset_results[b_l].parameters["A_1"].value == pytest.approx(22.0, abs=1.0)
    # At 100 G the decoupled Keren curve trades A_1 against A_bg, so check the
    # percent-scale amplitude is unclamped and total t=0 asymmetry is preserved.
    fit_100 = result.dataset_results[100.0].parameters
    assert fit_100["A_1"].value > 10.0
    assert fit_100["A_1"].value + fit_100["A_bg"].value == pytest.approx(23.5, abs=0.5)
    _assert_no_scale_or_field_warnings(caught)


def test_fitting_rst_background_bounds_match_registry_and_percent_scale():
    assert get_param_info("A_bg").default_min is None
    assert get_param_info("baseline").default_min is None
    code = _extract_rst_python_block("docs/reference/fitting.rst", ".. _fit-bg-amplitude-tf:")
    ns, _, _ = _exec_snippet(code)
    bg = ns["bg"]
    assert bg.value <= -1.0
    assert bg.min is not None and bg.min <= -20.0
    assert bg.max is not None and bg.max >= 20.0


def test_composite_models_and_installation_snippets_use_percent_scale():
    seed_code = _extract_rst_python_block(
        "docs/reference/composite_models.rst",
        "Seeding a model for a dataset",
    )
    record = _synthetic_exp_dataset(a0=20.0, rate=1.0, baseline=2.0, seed=53)
    ns, _, _ = _exec_snippet(seed_code, {"record": record})
    assert ns["seeds"]["A_1"].value > 10.0
    assert ns["seeds"]["A_bg"].value > 1.0

    ps_code = _extract_rst_python_block(
        "docs/reference/composite_models.rst",
        "Always read ``.param_names`` before building a ``ParameterSet``",
        occurrence=3,
    )
    ps_code = "\n".join(line for line in ps_code.splitlines() if not line.startswith("ps[0]"))
    ps_ns, _, _ = _exec_snippet(ps_code)
    assert ps_ns["ps"]["A_1"].value >= 10.0

    install_code = _extract_rst_python_block(
        "docs/getting_started/installation.rst",
        "Verifying installation",
    )
    _, _, out = _exec_snippet(install_code)
    last_value = float(out.strip().splitlines()[-1])
    assert last_value == pytest.approx(30.0)
