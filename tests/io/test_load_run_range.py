"""RED target for branch ``fix/load-series-ergonomics`` (Phase 2, finding #6).

Round-2 GUI testing: the native Open dialog's File-name field truncates a long
quoted list (~15 names / ~256 chars), so loading a contiguous run series (e.g.
BiSCCO 1276–1289, ALC-TCNQ 19489–19519) had to be split into batches by hand.

Desired behaviour: a "load run range" path that takes a folder + first/last run
number (and the run prefix) and resolves the contiguous set of existing files,
bypassing the dialog's length limit. Core resolution should be a pure, testable
helper (GUI-agnostic); the GUI adds a "Load run range…" entry that calls it.

This is design-led (helper name/location + the GUI entry are the implementer's
call). The test pins the *behaviour* of the core resolver. xfail(strict) until it
exists; corpus-conditional so CI stays green.
"""

from __future__ import annotations

import errno
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.corpus import corpus_path, requires_corpus

_BISCCO = corpus_path("Superconductivity/A high-Tc cuprate/Data")


@requires_corpus(_BISCCO)
def test_resolve_run_range_expands_contiguous_series() -> None:
    from asymmetry.core.io import resolve_run_range

    files = resolve_run_range(_BISCCO, 1276, 1289, prefix="MUSR")
    # 1276–1289 inclusive = 14 contiguous runs, sorted by run number, all existing.
    assert len(files) == 14
    assert all(Path(f).exists() for f in files)
    assert Path(files[0]).name.endswith("1276.nxs")
    assert Path(files[-1]).name.endswith("1289.nxs")


# ── corpus-free unit coverage (runs on CI) ───────────────────────────────────


def _touch(folder: Path, name: str) -> Path:
    path = folder / name
    path.write_bytes(b"")
    return path


def test_resolve_run_range_is_inclusive_sorted_and_padding_agnostic(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    for run in (8, 9, 10, 11, 12):
        _touch(tmp_path, f"MUSR{run:08d}.nxs")

    files = resolve_run_range(tmp_path, 9, 11, prefix="MUSR")

    assert [Path(f).name for f in files] == [
        "MUSR00000009.nxs",
        "MUSR00000010.nxs",
        "MUSR00000011.nxs",
    ]


def test_resolve_run_range_skips_gaps_silently(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    for run in (100, 102, 105):  # 101, 103, 104 missing
        _touch(tmp_path, f"MUSR{run:08d}.nxs")

    files = resolve_run_range(tmp_path, 100, 105, prefix="MUSR")

    assert [Path(f).name for f in files] == [
        "MUSR00000100.nxs",
        "MUSR00000102.nxs",
        "MUSR00000105.nxs",
    ]


def test_resolve_run_range_auto_detects_single_prefix(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    for run in (5, 6, 7):
        _touch(tmp_path, f"EMU{run:08d}.nxs")

    files = resolve_run_range(tmp_path, 5, 7)  # no prefix given

    assert len(files) == 3
    assert all(Path(f).name.startswith("EMU") for f in files)


def test_resolve_run_range_ignores_nonloader_extensions(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    _touch(tmp_path, "MUSR00000020.nxs")
    _touch(tmp_path, "MUSR00000021.nxs")
    _touch(tmp_path, "MUSR00000020.txt")  # sidecar log — must be ignored
    _touch(tmp_path, "MUSR00000022.log")

    files = resolve_run_range(tmp_path, 20, 22, prefix="MUSR")

    assert [Path(f).suffix for f in files] == [".nxs", ".nxs"]


def test_resolve_run_range_can_restrict_to_one_extension(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    _touch(tmp_path, "MUSR00000030.nxs")
    _touch(tmp_path, "MUSR00000031.bin")

    files = resolve_run_range(tmp_path, 30, 31, prefix="MUSR", ext="nxs")

    assert [Path(f).name for f in files] == ["MUSR00000030.nxs"]


def test_resolve_run_range_raises_on_mixed_prefixes_without_prefix(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    _touch(tmp_path, "MUSR00000040.nxs")
    _touch(tmp_path, "EMU00000041.nxs")

    with pytest.raises(ValueError, match="Multiple run prefixes"):
        resolve_run_range(tmp_path, 40, 41)


def test_resolve_run_range_empty_when_nothing_in_range(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    _touch(tmp_path, "MUSR00000050.nxs")

    assert resolve_run_range(tmp_path, 60, 70, prefix="MUSR") == []


def test_resolve_run_range_raises_on_bad_inputs(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range

    with pytest.raises(ValueError, match="does not exist or is not a directory"):
        resolve_run_range(tmp_path / "nope", 1, 5)

    with pytest.raises(ValueError, match="is after end"):
        resolve_run_range(tmp_path, 9, 1, prefix="MUSR")


def test_scan_run_files_distinguishes_folder_loops_from_access_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asymmetry.core.io import run_range, scan_run_files

    error = OSError(errno.ELOOP, "Too many symbolic links", tmp_path)

    def blocked_scandir(folder: Path):
        assert folder == tmp_path
        raise error

    monkeypatch.setattr(run_range, "os", SimpleNamespace(scandir=blocked_scandir))
    with pytest.raises(ValueError, match="does not exist or is not a directory"):
        scan_run_files(tmp_path)

    error = PermissionError(errno.EACCES, "Permission denied", tmp_path)
    with pytest.raises(PermissionError) as exc_info:
        scan_run_files(tmp_path)
    assert exc_info.value is error


def test_scan_run_files_reports_truncated_when_folder_exceeds_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4: a facility folder with more entries than the scan cap must not
    hang on an unbounded stat+regex-per-entry scan — scan_run_files bounds
    the directory walk and flags the result as truncated."""
    from asymmetry.core.io import run_range
    from asymmetry.core.io.run_range import scan_run_files

    monkeypatch.setattr(run_range, "DEFAULT_MAX_SCAN_ENTRIES", 50)

    for run in range(60):
        _touch(tmp_path, f"MUSR{run:08d}.nxs")

    result = scan_run_files(tmp_path)

    assert result.truncated is True
    assert len(result.entries) == 50
    assert len(run_range.resolve_run_range(tmp_path, 0, 59, prefix="MUSR")) == 50


def test_scan_run_files_not_truncated_when_folder_within_cap(tmp_path: Path) -> None:
    from asymmetry.core.io.run_range import scan_run_files

    for run in range(5):
        _touch(tmp_path, f"MUSR{run:08d}.nxs")

    result = scan_run_files(tmp_path)

    assert result.truncated is False
    assert len(result.entries) == 5


def test_scan_run_files_follows_file_symlinks_and_skips_loops(tmp_path: Path) -> None:
    from asymmetry.core.io import resolve_run_range, scan_run_files

    original = _touch(tmp_path, "MUSR00000012.nxs")
    linked = tmp_path / "MUSR00000023.nxs"
    loop = tmp_path / "MUSR00000034.nxs"
    try:
        linked.symlink_to(original.name)
        loop.symlink_to(loop.name)
    except NotImplementedError:
        pytest.skip("Symlinks are unavailable on this platform")
    except OSError as exc:
        privilege_or_support = (errno.EACCES, errno.EPERM, errno.ENOSYS, errno.ENOTSUP)
        windows_error = getattr(exc, "winerror", None)
        if exc.errno not in privilege_or_support and windows_error not in (50, 1314):
            raise
        pytest.skip(f"Cannot create symlinks on the test filesystem: {exc}")

    result = scan_run_files(tmp_path)
    assert result.entries == [("MUSR", 12, original), ("MUSR", 23, linked)]
    assert resolve_run_range(tmp_path, 12, 34, prefix="MUSR") == [original, linked]


@pytest.mark.parametrize("cancel", [False, True])
def test_scan_run_files_streams_until_cap_or_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    from asymmetry.core.io import run_range, scan_run_files

    for run in range(10):
        _touch(tmp_path, f"MUSR{run:08d}.nxs")

    count = 0
    real_scandir = run_range.os.scandir

    @contextmanager
    def tracked_scandir(folder):
        def count_entries(entries):
            nonlocal count
            for entry in entries:
                count += 1
                yield entry

        with real_scandir(folder) as entries:
            yield count_entries(entries)

    def cancel_check():
        if count == 3:
            raise InterruptedError("Scan cancelled")

    monkeypatch.setattr(run_range, "os", SimpleNamespace(scandir=tracked_scandir))
    if cancel:
        with pytest.raises(InterruptedError, match="Scan cancelled"):
            scan_run_files(tmp_path, max_entries=5, cancel_check=cancel_check)
        assert count == 3
    else:
        result = scan_run_files(tmp_path, max_entries=5)
        assert result.truncated
        assert len(result.entries) == 5
        assert count == 6
