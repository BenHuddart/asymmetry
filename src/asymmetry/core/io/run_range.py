"""Resolve a contiguous run series to its files, bypassing the Open dialog.

The native Open dialog's File-name field truncates a long quoted list (~15
names / ~256 chars), so loading a contiguous run series (e.g. BiSCCO 1276–1289)
had to be split into batches by hand. :func:`resolve_run_range` expands a
folder plus an inclusive first/last run number into the sorted set of existing
files, so the GUI can load the whole series in one shot.

This is a pure, GUI-free filesystem helper: it only inspects names and existence
in one folder; it never opens or parses the data files.
"""

from __future__ import annotations

import errno
import itertools
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from asymmetry.core.io.base import LoaderRegistry

#: Filename = leading (non-digit-terminated) prefix + trailing run-number digits.
#: ``MUSR00001276`` → prefix ``"MUSR"``, run number ``1276`` (padding-agnostic).
_NAME_RE = re.compile(r"^(?P<prefix>.*?)(?P<num>\d+)$")

#: Default cap on directory entries inspected by :func:`scan_run_files`. Some
#: facility folders hold tens of thousands of files (often on a network
#: mount), so the scan limits directory reads and matching work.
DEFAULT_MAX_SCAN_ENTRIES = 20_000


@dataclass(frozen=True)
class ScanRunFilesResult:
    """Result of :func:`scan_run_files`: matched entries plus a truncation flag."""

    entries: list[tuple[str, int, Path]]
    #: True when the folder held more directory entries than the scan cap, so
    #: ``entries`` may be missing runs that exist beyond the inspected prefix.
    truncated: bool


def _parse_stem(stem: str) -> tuple[str, int] | None:
    """Split a filename stem into ``(prefix, run_number)``, or ``None``."""
    match = _NAME_RE.match(stem)
    if match is None:
        return None
    return match.group("prefix"), int(match.group("num"))


def _allowed_extensions(ext: str | None) -> set[str]:
    """Extensions to scan: the given one, else every loader-registered one."""
    if ext is None:
        return {e.lower() for e in LoaderRegistry.supported_extensions()}
    return {f".{ext.lstrip('.').lower()}"}


def scan_run_files(
    folder: str | Path,
    *,
    ext: str | None = None,
    max_entries: int | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> ScanRunFilesResult:
    """Parse every run file in ``folder`` into ``(prefix, run_number, path)``.

    Non-recursive; only files whose extension a loader claims (or ``ext`` when
    given) are considered, so sidecar logs are ignored. The list is sorted by
    run number. Useful for prefilling a run-range dialog (prefix + min/max run)
    from a chosen folder. Raises :class:`ValueError` if ``folder`` is not a
    directory.

    At most ``max_entries`` (default :data:`DEFAULT_MAX_SCAN_ENTRIES`)
    directory entries are inspected — a facility folder can hold tens of
    thousands of files. When the folder holds more entries than the cap,
    ``result.truncated`` is ``True``. The inspected entries follow filesystem
    iteration order, so the sorted result may omit some in-range runs.

    If supplied, ``cancel_check`` may raise an exception to stop the scan.
    It is called before opening the folder and between directory entries.
    """
    folder = Path(folder)
    cap = DEFAULT_MAX_SCAN_ENTRIES if max_entries is None else max_entries
    allowed = _allowed_extensions(ext)
    if cancel_check is not None:
        cancel_check()
    try:
        directory = os.scandir(folder)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            raise
        raise ValueError(
            f"Run-range folder does not exist or is not a directory: {folder}"
        ) from exc
    found: list[tuple[str, int, Path]] = []
    truncated = False
    with directory as entries:
        for index, entry in enumerate(itertools.islice(entries, cap + 1)):
            if cancel_check is not None:
                cancel_check()
            if index == cap:
                truncated = True
                break
            path = folder / entry.name
            if path.suffix.lower() not in allowed:
                continue
            # Path.is_file() treats a symlink loop as a non-file.
            is_file = path.is_file() if entry.is_symlink() else entry.is_file()
            if not is_file:
                continue
            parsed = _parse_stem(path.stem)
            if parsed is not None:
                name_prefix, run_number = parsed
                found.append((name_prefix, run_number, path))
    found.sort(key=lambda item: item[1])
    return ScanRunFilesResult(entries=found, truncated=truncated)


def resolve_run_range(
    folder: str | Path,
    first: int,
    last: int,
    *,
    prefix: str | None = None,
    ext: str | None = None,
) -> list[Path]:
    """Expand ``folder`` + inclusive ``[first, last]`` run range to sorted files.

    Scans ``folder`` (non-recursively) for files whose extension a loader
    claims — so sidecar logs (``.txt``/``.mon``) are ignored — parses the
    trailing digit group of each name as its run number, and returns the
    existing files whose run number falls in ``[first, last]``, sorted by run
    number. The match is padding-agnostic: ``MUSR00001276`` resolves to run
    ``1276`` regardless of zero-pad width.

    Parameters
    ----------
    folder : str or Path
        Directory holding the run files. Must exist and be a directory.
    first, last : int
        Inclusive run-number bounds. ``first`` must not exceed ``last``.
    prefix : str, optional
        Instrument/file prefix (e.g. ``"MUSR"``), matched case-insensitively
        against the leading text of each name. When *None*, the prefix is
        auto-detected from the files that fall in the range: exactly one
        prefix must be present, else a :class:`ValueError` lists the
        candidates so the caller can disambiguate.
    ext : str, optional
        Restrict the scan to a single extension (e.g. ``"nxs"`` or ``".nxs"``).
        When *None*, every loader-registered extension is considered.

    Returns
    -------
    list[pathlib.Path]
        Existing files in ``[first, last]``, sorted ascending by run number.
        **Gaps are skipped silently** — missing run numbers are simply absent,
        so a non-contiguous corpus yields the runs that do exist. An empty list
        means the folder held no matching runs in range (not an error).

    Raises
    ------
    ValueError
        If ``folder`` does not exist or is not a directory, if ``first > last``,
        or if ``prefix`` is *None* and the in-range files carry more than one
        distinct prefix.
    """
    if first > last:
        raise ValueError(f"Run-range start {first} is after end {last}")

    wanted_prefix = prefix.lower() if prefix is not None else None

    candidates = [
        (name_prefix, run_number, path)
        for name_prefix, run_number, path in scan_run_files(folder, ext=ext).entries
        if first <= run_number <= last
        and (wanted_prefix is None or name_prefix.lower() == wanted_prefix)
    ]

    if wanted_prefix is None:
        distinct = sorted({name_prefix for name_prefix, _, _ in candidates})
        if len(distinct) > 1:
            shown = ", ".join(repr(p) for p in distinct)
            raise ValueError(
                f"Multiple run prefixes found in range [{first}, {last}]: {shown}. "
                "Pass prefix= to choose one."
            )

    return [path for _, _, path in candidates]
