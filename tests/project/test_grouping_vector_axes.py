"""Projection axes and their alphas when a grouping request is applied to a run."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.instrument import active_projection_pairs
from asymmetry.core.project.grouping_application import (
    resolve_vector_alpha_values,
)
from asymmetry.core.project.grouping_request import persistent_grouping_for_run
from asymmetry.core.project.grouping_timing import normalize_grouping_axis
from tests.grouping_datasets import (
    apply_grouping,
    make_dataset,
)


def _gps_wep_dataset(run_number: int = 6001) -> MuonDataset:
    """A GPS run with four flat histograms (F, B, U, D) for WEP reduction.

    Constant counts make the reduced asymmetry constant and easy to predict:
    with A = (F - alpha B) / (F + alpha B),
      FB (F=100, B=80): alpha 0.75 -> 0.25 (25%);  alpha 1.0 -> 0.111 (11.1%)
      UD (U=120, D=60): alpha 1.0  -> 0.333 (33.3%)
    """
    n = 4
    f = np.full(n, 100.0)
    b = np.full(n, 80.0)
    u = np.full(n, 120.0)
    d = np.full(n, 60.0)
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(counts=f, bin_width=0.01, t0_bin=0),
            Histogram(counts=b, bin_width=0.01, t0_bin=0),
            Histogram(counts=u, bin_width=0.01, t0_bin=0),
            Histogram(counts=d, bin_width=0.01, t0_bin=0),
        ],
        metadata={"run_number": run_number, "facility": "PSI"},
        grouping={},
    )
    t = np.arange(n, dtype=float) * 0.01
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": run_number, "facility": "PSI"},
        run=run,
    )


def _gps_wep_payload(vector_axis: str = "FB") -> dict:
    """Grouping payload mirroring the GPS ``WEP`` preset (FB alpha 0.75, UD 1.0)."""
    forward_group, backward_group = (1, 2) if vector_axis == "FB" else (3, 4)
    return {
        "groups": {1: [1], 2: [2], 3: [3], 4: [4]},
        "group_names": {1: "F", 2: "B", 3: "U", 4: "D"},
        "projections": [
            {"label": "FB", "forward_group": 1, "backward_group": 2, "alpha": 0.75},
            {"label": "UD", "forward_group": 3, "backward_group": 4, "alpha": 1.0},
        ],
        "forward_group": forward_group,
        "backward_group": backward_group,
        "vector_axis": vector_axis,
        "instrument": "GPS",
        "alpha": 1.0,
        "t0_bin": 0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }


def test_apply_grouping_vector_axis_overrides_forward_backward() -> None:
    dataset = make_dataset(7450, with_grouping=False)
    payload = {
        "groups": {
            1: [1],
            2: [2],
            3: [1],
            4: [2],
            5: [1],
            6: [2],
        },
        "group_names": {
            1: "Pz Forward",
            2: "Pz Backward",
            3: "Py Top",
            4: "Py Bottom",
            5: "Px Left",
            6: "Px Right",
        },
        "forward_group": 1,
        "backward_group": 2,
        "vector_axis": "P_x",
        "instrument": "EMU",
        "alpha": 1.0,
        "alpha_x": 1.7,
        "alpha_y": 1.3,
        "alpha_z": 1.1,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }
    applied, _ = apply_grouping(dataset, payload)
    assert applied is True
    assert dataset.run is not None
    assert dataset.run.grouping["forward_group"] == 5
    assert dataset.run.grouping["backward_group"] == 6
    assert dataset.run.grouping["vector_axis"] == "P_x"
    assert "instrument" not in dataset.run.grouping
    assert dataset.run.grouping["alpha"] == pytest.approx(1.0)
    assert dataset.run.grouping["alpha_x"] == pytest.approx(1.7)
    assert dataset.run.grouping["alpha_y"] == pytest.approx(1.3)
    assert dataset.run.grouping["alpha_z"] == pytest.approx(1.1)
    np.testing.assert_allclose(dataset.asymmetry, 100 * (1 - 1.7 * 0.8) / (1 + 1.7 * 0.8))


def test_normalize_vector_axis_passes_through_tf_label() -> None:
    """Non-canonical projection labels survive normalization; ALL/None kept."""
    assert normalize_grouping_axis("Top-Bottom") == "Top-Bottom"
    assert normalize_grouping_axis("Fwd-Back") == "Fwd-Back"
    assert normalize_grouping_axis("  Left-Right ") == "Left-Right"
    assert normalize_grouping_axis("All") == "ALL"
    assert normalize_grouping_axis(None) is None
    assert normalize_grouping_axis("") is None
    # Canonical aliases still fold to the canonical form.
    assert normalize_grouping_axis("px") == "P_x"


def test_extract_grouping_overrides_includes_vector_axis() -> None:
    dataset = make_dataset(7451, with_grouping=True)
    assert dataset.run is not None
    dataset.run.grouping["vector_axis"] = "P_y"
    dataset.run.grouping["instrument"] = "MuSR"
    dataset.run.grouping["alpha_x"] = 1.05
    dataset.run.grouping["alpha_y"] = 1.15
    dataset.run.grouping["alpha_z"] = 1.25

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["vector_axis"] == "P_y"
    assert "instrument" not in payload
    assert payload["alpha_x"] == pytest.approx(1.05)
    assert payload["alpha_y"] == pytest.approx(1.15)
    assert payload["alpha_z"] == pytest.approx(1.25)


def test_declared_projections_drive_axis_without_canonical_names() -> None:
    """Explicit projections resolve even when group names are non-canonical."""
    dataset = make_dataset(7452, with_grouping=False)
    payload = {
        "groups": {1: [1], 2: [2], 3: [1], 4: [2], 5: [1], 6: [2]},
        "group_names": {1: "G1", 2: "G2", 3: "G3", 4: "G4", 5: "G5", 6: "G6"},
        "projections": [
            {"label": "P_x", "forward_group": 5, "backward_group": 6},
            {"label": "P_y", "forward_group": 3, "backward_group": 4},
            {"label": "P_z", "forward_group": 1, "backward_group": 2},
        ],
        "forward_group": 1,
        "backward_group": 2,
        "vector_axis": "P_x",
        "instrument": "EMU",
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run is not None
    # The declared P_x pair (5/6) overrides forward/backward despite the
    # generic group names that the legacy name-matching could never resolve.
    assert dataset.run.grouping["forward_group"] == 5
    assert dataset.run.grouping["backward_group"] == 6
    stored = dataset.run.grouping["projections"]
    assert [p["label"] for p in stored] == ["P_x", "P_y", "P_z"]
    # Projections survive extraction for project save.
    payload_out = persistent_grouping_for_run(dataset.run)
    assert payload_out is not None
    assert [p["label"] for p in payload_out["projections"]] == ["P_x", "P_y", "P_z"]


def test_partial_projection_set_applies_without_keyerror() -> None:
    """A projection set with no canonical P_z must not crash the apply path."""
    dataset = make_dataset(7454, with_grouping=False)
    payload = {
        "groups": {1: [1], 2: [2], 3: [1], 4: [2]},
        "group_names": {1: "TB Fwd", 2: "TB Bwd", 3: "FB Fwd", 4: "FB Bwd"},
        "projections": [
            {"label": "Top-Bottom", "forward_group": 1, "backward_group": 2},
            {"label": "Fwd-Back", "forward_group": 3, "backward_group": 4},
        ],
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run is not None
    # With no P_z, the first declared projection's pair is selected.
    assert dataset.run.grouping["forward_group"] == 1
    assert dataset.run.grouping["backward_group"] == 2


def test_switching_off_vector_preset_clears_stale_projections() -> None:
    """An explicit empty projections list must not inherit the old ones."""
    dataset = make_dataset(7455, with_grouping=False)
    vector_payload = {
        "groups": {1: [1], 2: [2], 3: [1], 4: [2], 5: [1], 6: [2]},
        "projections": [
            {"label": "P_x", "forward_group": 5, "backward_group": 6},
            {"label": "P_y", "forward_group": 3, "backward_group": 4},
            {"label": "P_z", "forward_group": 1, "backward_group": 2},
        ],
        "forward_group": 1,
        "backward_group": 2,
        "vector_axis": "P_z",
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }
    apply_grouping(dataset, vector_payload)
    assert "projections" in dataset.run.grouping

    # Re-apply a single-pair grouping that explicitly carries no projections
    # (the dialog now always emits an empty list).
    longitudinal_payload = {
        "groups": {1: [1], 2: [2]},
        "group_names": {1: "Forward", 2: "Backward"},
        "projections": [],
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }
    apply_grouping(dataset, longitudinal_payload)

    assert "projections" not in dataset.run.grouping
    assert not active_projection_pairs(dataset.run.grouping)


def test_apply_grouping_vector_axis_falls_back_to_scalar_alpha_when_axis_keys_missing() -> None:
    dataset = make_dataset(7452, with_grouping=False)
    payload = {
        "groups": {
            1: [1],
            2: [2],
            3: [1],
            4: [2],
            5: [1],
            6: [2],
        },
        "group_names": {
            1: "Pz Forward",
            2: "Pz Backward",
            3: "Py Top",
            4: "Py Bottom",
            5: "Px Left",
            6: "Px Right",
        },
        "forward_group": 1,
        "backward_group": 2,
        "vector_axis": "P_y",
        "alpha": 1.4,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run is not None
    assert dataset.run.grouping["alpha"] == pytest.approx(1.4)
    assert dataset.run.grouping["alpha_x"] == pytest.approx(1.4)
    assert dataset.run.grouping["alpha_y"] == pytest.approx(1.4)
    assert dataset.run.grouping["alpha_z"] == pytest.approx(1.4)


def test_resolve_vector_alpha_values_consumes_declared_projection_alpha() -> None:
    """Each declared projection contributes its own alpha keyed by label."""
    grouping = _gps_wep_payload()
    resolved = resolve_vector_alpha_values(grouping, None)
    assert resolved["FB"] == pytest.approx(0.75)
    assert resolved["UD"] == pytest.approx(1.0)


def test_resolve_vector_alpha_values_projection_without_alpha_uses_base() -> None:
    """A projection dict with no explicit alpha falls back to the base alpha
    (legacy groupings whose projections predate per-projection alpha)."""
    grouping = {
        "alpha": 1.3,
        "projections": [{"label": "Top-Bottom", "forward_group": 1, "backward_group": 2}],
    }
    resolved = resolve_vector_alpha_values(grouping, None)
    assert resolved["Top-Bottom"] == pytest.approx(1.3)


def test_resolve_vector_alpha_values_canonical_keys_win_over_declared() -> None:
    """EMU is one case: the alpha_x/y/z keys override the declared projection
    alpha, so the canonical vector behaviour is unchanged."""
    grouping = {
        "alpha": 1.0,
        "alpha_x": 1.7,
        "projections": [
            {"label": "P_x", "forward_group": 5, "backward_group": 6, "alpha": 1.0},
            {"label": "P_y", "forward_group": 3, "backward_group": 4, "alpha": 1.0},
            {"label": "P_z", "forward_group": 1, "backward_group": 2, "alpha": 1.0},
        ],
    }
    resolved = resolve_vector_alpha_values(grouping, None)
    assert resolved["P_x"] == pytest.approx(1.7)
    # P_y/P_z have no override key -> base alpha, not the declared 1.0 path.
    assert resolved["P_y"] == pytest.approx(1.0)
    assert resolved["P_z"] == pytest.approx(1.0)


def test_apply_grouping_wep_reduces_fb_with_declared_alpha() -> None:
    """The GPS WEP FB projection reduces with its declared alpha (0.75),
    not the base alpha (which would give 11.1%)."""
    dataset = _gps_wep_dataset()
    applied, _ = apply_grouping(dataset, _gps_wep_payload("FB"))
    assert applied is True
    assert dataset.run is not None
    assert dataset.run.grouping["forward_group"] == 1
    assert dataset.run.grouping["backward_group"] == 2
    assert dataset.run.grouping["alpha"] == pytest.approx(1.0)
    # A = (100 - 0.75*80) / (100 + 0.75*80) = 40/160 = 0.25 -> 25%.
    np.testing.assert_allclose(dataset.asymmetry, 25.0)


def test_apply_grouping_wep_reduces_ud_with_declared_alpha() -> None:
    """The GPS WEP UD projection reduces with its declared alpha (1.0)."""
    dataset = _gps_wep_dataset()
    applied, _ = apply_grouping(dataset, _gps_wep_payload("UD"))
    assert applied is True
    assert dataset.run is not None
    assert dataset.run.grouping["forward_group"] == 3
    assert dataset.run.grouping["backward_group"] == 4
    assert dataset.run.grouping["alpha"] == pytest.approx(1.0)
    # A = (120 - 60) / (120 + 60) = 60/180 = 0.333 -> 33.3%.
    np.testing.assert_allclose(dataset.asymmetry, 100.0 / 3.0)


def test_per_projection_alpha_round_trips_through_grouping_overrides() -> None:
    """Per-projection alpha survives extract -> re-apply (project save/load),
    so the FB pair still reduces with 0.75 on the reloaded dataset."""
    source = _gps_wep_dataset(6002)
    apply_grouping(source, _gps_wep_payload("FB"))

    overrides = persistent_grouping_for_run(source.run)
    assert overrides is not None
    by_label = {p["label"]: p for p in overrides["projections"]}
    assert by_label["FB"]["alpha"] == pytest.approx(0.75)
    assert by_label["UD"]["alpha"] == pytest.approx(1.0)

    reloaded = _gps_wep_dataset(6003)
    applied, _ = apply_grouping(reloaded, overrides)
    assert applied is True
    assert reloaded.run.grouping["alpha"] == pytest.approx(1.0)
    np.testing.assert_allclose(reloaded.asymmetry, 25.0)


def test_apply_grouping_tf_projection_uses_declared_alpha_over_base() -> None:
    """A MuSR/HiFi transverse-field projection reduces with its own declared
    alpha, not the differing base alpha shared by the grouping."""
    dataset = _gps_wep_dataset(6010)  # four flat histograms: F/B/U/D counts
    payload = {
        "groups": {1: [1], 2: [2], 3: [3], 4: [4]},
        "group_names": {
            1: "Top-Bottom Top",
            2: "Top-Bottom Bottom",
            3: "Fwd-Back Forward",
            4: "Fwd-Back Backward",
        },
        "projections": [
            {"label": "Top-Bottom", "forward_group": 1, "backward_group": 2, "alpha": 1.0},
            {"label": "Fwd-Back", "forward_group": 3, "backward_group": 4, "alpha": 1.0},
        ],
        "forward_group": 1,
        "backward_group": 2,
        "vector_axis": "Top-Bottom",
        "instrument": "MuSR",
        "alpha": 1.5,  # authored fallback remains separate from the active pair
        "t0_bin": 0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }
    applied, _ = apply_grouping(dataset, payload)
    assert applied is True
    assert dataset.run.grouping["alpha"] == pytest.approx(1.5)
    # A = (100 - 1.0*80) / (100 + 1.0*80) = 20/180 = 0.111 -> 11.1%
    # (base alpha 1.5 would give (100-120)/(100+120) = -9.1%).
    np.testing.assert_allclose(dataset.asymmetry, 100.0 / 9.0)


def test_normalize_vector_axis_supports_all() -> None:
    assert normalize_grouping_axis("All") == "ALL"
