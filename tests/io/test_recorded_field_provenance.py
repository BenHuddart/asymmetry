"""Loaders distinguish measured fields from numeric defaults."""

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("magnitude", "sidecar", "numeric_field", "source"),
    [
        (None, "", 20900.0, "unrecorded"),
        (b"unavailable", "", 20900.0, "unrecorded"),
        (None, "nan", float("nan"), "unrecorded"),
        (None, "inf", float("inf"), "unrecorded"),
        (None, "-inf", float("-inf"), "unrecorded"),
        (None, "0", 20900.0, "main+sweep"),
        (0.0, "100", 20900.0, "main+sweep"),
    ],
)
def test_nexus_main_field_preserves_unknown_sweep(
    tmp_path, magnitude, sidecar, numeric_field, source
):
    from asymmetry.core.io import load
    from tests.io.test_nexus_loader import _write_log, _write_v2_file, h5py

    path = tmp_path / "musr0002468.nxs"
    _write_v2_file(path, magnetic_field=magnitude)
    with h5py.File(path, "a") as data:
        entry = next(group for group in data.values() if "sample" in group)
        _write_log(entry, "Field_Main", [0, 10], [20900, 20900])
        _write_log(entry, "Field_Z", [0, 10], [0, 0])
    if sidecar:
        path.with_suffix(".log").write_text(
            f"0\ta_selected_magnet\tDanfysik\n1\tField_Danfysik\t{sidecar}\n"
        )
    dataset = load(str(path))

    np.testing.assert_equal(dataset.field, numeric_field)
    assert dataset.metadata["field_source"] == dataset.run.metadata["field_source"] == source


@pytest.mark.parametrize("suffix", ["bin", "mdu", "root"])
@pytest.mark.parametrize(
    ("raw", "numeric_field", "source"),
    [
        ("", 0.0, "unrecorded"),
        ("nan", 0.0, "unrecorded"),
        ("1e999 G", float("inf"), "unrecorded"),
        ("0 G", 0.0, None),
    ],
)
def test_psi_and_root_field_defaults_are_unrecorded(tmp_path, suffix, raw, numeric_field, source):
    from asymmetry.core.io import load
    from tests.io.test_psi_loader import _write_psi_bin, _write_psi_mdu

    path = tmp_path / f"run2468.{suffix}"
    if suffix == "bin":
        _write_psi_bin(path, field=raw.encode())
    elif suffix == "mdu":
        _write_psi_mdu(path)
        path.write_bytes(path.read_bytes().replace(b"1.0G      ", raw.encode().ljust(10), 1))
    else:
        uproot = pytest.importorskip("uproot")
        from tests.io.test_root_loader import _write_musrroot_directory

        _write_musrroot_directory(path)
        with uproot.update(path) as data:
            data["RunHeader/RunInfo/Sample Magnetic Field"] = raw
    dataset = load(str(path))

    np.testing.assert_equal(dataset.field, numeric_field)
    assert (
        dataset.metadata.get("field_source") == dataset.run.metadata.get("field_source") == source
    )
