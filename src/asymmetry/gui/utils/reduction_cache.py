"""GUI-layer memo cache for the two uncached time-domain reductions.

Dataset switching and view toggles re-run two reductions on every paint:

* ``build_grouped_time_domain_datasets`` (Groups / Raw-counts view), and
* the ``bunch > 1`` counts-first re-reduction (2--4x per render).

Both are pure functions of a run's histograms plus its grouping recipe, so a
switch back to a run/view already computed can reuse the result instead of
recomputing (~1 s reduce / ~0.4 s grouped build at 128x1M). :class:`ReductionCache`
is a byte-budgeted LRU keyed by run identity + a caller-supplied recipe key that
must embed everything the wrapped function reads, so a grouping edit never serves
stale data (see the wiring in ``mainwindow.py`` for the exact keys).

Design notes:

* **Keying is correctness by construction.** The caller builds the key from the
  grouping digest plus every field the reduction reads that the digest omits
  (alpha, forward/backward group, deadtime mode, per-detector t0 overrides,
  good_frames, period selection, the display bunch multiplier). A changed key is
  a fresh entry; a stale key can never hit.
* **Lifetime.** ``Run`` is an unhashable dataclass, so entries key on ``id(run)``
  and register a :func:`weakref.finalize` on first insertion. When the run is
  garbage collected its entries are dropped, which also prevents an ``id`` reused
  by a later object from aliasing a dead run's entries.
* **Aliasing.** The cache returns the *stored* object; callers that hand the
  result to code that may mutate it in place must copy on the way out. The two
  ``mainwindow.py`` wrappers do (a memcpy is negligible against the reduction).
* **Threading.** GUI-thread only. All current call sites run on the GUI thread;
  the cache takes no locks. Do not call it from a worker thread.
"""

from __future__ import annotations

import hashlib
import logging
import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TypeVar, cast

import numpy as np

from asymmetry.core.utils.perf import perf_logging_enabled
from asymmetry.gui.tasks import check_task_cancelled
from asymmetry.gui.utils.scientific_input import ScientificInputDialog

logger = logging.getLogger("asymmetry.perf")

T = TypeVar("T")

#: Default LRU byte budget across all runs and kinds (256 MiB).
_DEFAULT_BUDGET_BYTES = 256 * 1024 * 1024

#: Cap on live entries per ``(run, kind)``. A user toggling between two views or
#: two bunch factors ping-pongs between two entries; a third is browsing, where
#: the global LRU handles reuse.
_PER_RUN_KIND_CAP = 2


@dataclass
class _Entry:
    """One cached reduction result and its bookkeeping."""

    run_id: int
    kind: str
    value: object
    nbytes: int


class ReductionCache:
    """Byte-budgeted LRU cache for GUI-thread time-domain reductions.

    One instance is owned by ``MainWindow``. Entries are keyed by
    ``(id(run), kind, key)`` where ``key`` is a caller-built recipe tuple.
    """

    def __init__(self, budget_bytes: int = _DEFAULT_BUDGET_BYTES) -> None:
        self._budget_bytes = int(budget_bytes)
        #: Ordered oldest-first; move-to-end marks most-recently-used.
        self._entries: OrderedDict[tuple[int, str, tuple], _Entry] = OrderedDict()
        self._total_bytes = 0
        #: One finalize handle per live run id, so we register only once.
        self._finalizers: dict[int, weakref.finalize] = {}
        self.hits = 0
        self.misses = 0

    # ── public API ────────────────────────────────────────────────────

    def get_or_compute(
        self,
        run: object,
        kind: str,
        key: tuple,
        compute: Callable[[], T | None],
        nbytes: Callable[[T], int],
    ) -> T | None:
        """Return the cached result for ``(run, kind, key)`` or compute it.

        On a hit the entry is moved to most-recently-used and returned. On a
        miss ``compute()`` runs; a non-``None`` result is stored (subject to the
        budget) and returned. ``compute()`` returning ``None`` is *not* cached
        (the reductions return ``None`` for no-data / not-applicable inputs),
        and ``nbytes`` is never called on ``None``.

        A single result larger than the whole budget is returned uncached.
        """
        cached = self.lookup(run, kind, key)
        if cached is not None:
            return cast(T, cached)
        value = compute()
        if value is not None:
            self.store(run, kind, key, value, nbytes(value))
        return value

    def lookup(self, run: object, kind: str, key: tuple) -> object | None:
        """Read a cached reduction and update its recency on the GUI thread."""
        entry_key = (id(run), kind, key)
        cached = self._entries.get(entry_key)
        if cached is None:
            self.misses += 1
            self._log(kind, hit=False)
            return None
        self._entries.move_to_end(entry_key)
        self.hits += 1
        self._log(kind, hit=True)
        return cached.value

    def store(self, run: object, kind: str, key: tuple, value: object, nbytes: int) -> None:
        """Publish a completed reduction on the GUI thread."""
        size = int(nbytes)
        if size > self._budget_bytes:
            return
        run_id = id(run)
        entry_key = (run_id, kind, key)
        previous = self._entries.pop(entry_key, None)
        if previous is not None:
            self._total_bytes -= previous.nbytes
        self._register_finalizer(run)
        self._entries[entry_key] = _Entry(run_id, kind, value, size)
        self._total_bytes += size
        self._enforce_per_run_kind_cap(run_id, kind)
        self._evict_to_budget()

    def invalidate_run(self, run: object) -> None:
        """Drop every entry for ``run`` (belt-and-braces on wholesale edits).

        The key-embedded digest already makes grouping edits self-invalidating;
        this removes dead entries early rather than waiting for LRU pressure.
        """
        self._drop_run(id(run))

    def clear(self) -> None:
        """Drop all entries and finalizers."""
        self._entries.clear()
        self._total_bytes = 0
        for finalizer in self._finalizers.values():
            finalizer.detach()
        self._finalizers.clear()

    def __len__(self) -> int:
        return len(self._entries)

    # ── internals ─────────────────────────────────────────────────────

    def _register_finalizer(self, run: object) -> None:
        run_id = id(run)
        if run_id in self._finalizers:
            return
        # ``weakref.finalize`` fires when the run is garbage collected, dropping
        # its entries and guarding against a later object reusing this id.
        self._finalizers[run_id] = weakref.finalize(run, self._drop_run, run_id)

    def _drop_run(self, run_id: int) -> None:
        dead = [k for k in self._entries if k[0] == run_id]
        for k in dead:
            self._total_bytes -= self._entries.pop(k).nbytes
        finalizer = self._finalizers.pop(run_id, None)
        if finalizer is not None:
            finalizer.detach()

    def _enforce_per_run_kind_cap(self, run_id: int, kind: str) -> None:
        matching = [k for k in self._entries if k[0] == run_id and k[1] == kind]
        # OrderedDict preserves insertion/LRU order, so the front entries are the
        # least-recently-used for this (run, kind).
        while len(matching) > _PER_RUN_KIND_CAP:
            victim = matching.pop(0)
            self._total_bytes -= self._entries.pop(victim).nbytes

    def _evict_to_budget(self) -> None:
        while self._total_bytes > self._budget_bytes and self._entries:
            _key, entry = self._entries.popitem(last=False)
            self._total_bytes -= entry.nbytes
            self._drop_finalizer_if_orphaned(entry.run_id)

    def _drop_finalizer_if_orphaned(self, run_id: int) -> None:
        if any(k[0] == run_id for k in self._entries):
            return
        finalizer = self._finalizers.pop(run_id, None)
        if finalizer is not None:
            finalizer.detach()

    def _log(self, kind: str, *, hit: bool) -> None:
        if perf_logging_enabled():
            logger.info(
                "PERF gui.reduction_cache: %s kind=%s entries=%d bytes=%d",
                "hit" if hit else "miss",
                kind,
                len(self._entries),
                self._total_bytes,
            )


__all__ = ["ReductionCache"]


_INLINE_INPUT_BYTES = 64 * 1024


def capture_histogram_observation(run, *, facility, reference, parent):
    """Snapshot large reduction inputs through the existing cancellable worker."""
    from asymmetry.core.transform.preparation import histogram_observation

    return prepare_histogram_operation(
        run,
        reference=reference,
        parent=parent,
        prepare=partial(histogram_observation, run, facility=facility, reference=reference),
        label="Recording histogram observation…",
        context="Histogram observation",
        show_after_ms=400,
    )


def prepare_histogram_operation(
    run, *, reference, parent, prepare, label, context, show_after_ms=0
):
    """Keep substantial count preparation and snapshots on a cancellable worker."""
    from asymmetry.core.transform.preparation import observation_histograms

    histograms = observation_histograms(run)
    if reference is not None:
        histograms.extend(reference.histograms)
    size = sum(
        array.nbytes
        for hist in histograms
        for array in (hist.counts, hist.count_variance)
        if array is not None
    )
    if size <= _INLINE_INPUT_BYTES:
        return prepare(cancel_check=None)

    def capture(worker):
        return prepare(cancel_check=partial(check_task_cancelled, worker))

    dialog = ScientificInputDialog(parent, label, context)
    try:
        result = dialog.run(capture, show_after_ms=show_after_ms)
    finally:
        dialog.close()
        dialog.deleteLater()
    if result is None:
        raise ValueError(f"{context} snapshot cancelled")
    return result


def histogram_content_key(histograms, parent):
    """Fingerprint mutable source contents; keep large scans off the GUI thread."""
    return array_content_key(
        histogram_arrays(histograms),
        parent,
        message="Checking histogram data…",
        title="Histogram content check",
    )


def array_content_key(
    arrays, parent, *, message="Checking input data…", title="Input content check"
):
    """Fingerprint prepared input buffers with the shared cancellable worker."""
    if not histogram_scan_needs_worker(arrays):
        return histogram_array_fingerprints(arrays)
    dialog = ScientificInputDialog(parent, message, title)
    try:
        return dialog.run(partial(histogram_array_fingerprints, arrays))
    finally:
        dialog.close()
        dialog.deleteLater()


def histogram_arrays(histograms):
    return tuple(array for hist in histograms for array in (hist.counts, hist.count_variance))


def histogram_scan_needs_worker(arrays) -> bool:
    return sum(array.nbytes for array in arrays if array is not None) > _INLINE_INPUT_BYTES


def histogram_array_fingerprints(arrays, worker=None, *, cancel_check=None):
    """Fingerprint every source byte along with its shape and dtype."""
    if worker is not None:
        cancel_check = partial(check_task_cancelled, worker)
    records = []
    for array in arrays:
        if array is None:
            records.append(None)
            continue
        if cancel_check is not None:
            cancel_check()
        contiguous = np.ascontiguousarray(array)
        data = memoryview(contiguous).cast("B")
        digest = hashlib.sha256()
        for first in range(0, data.nbytes, 1024 * 1024):
            if cancel_check is not None:
                cancel_check()
            digest.update(data[first : first + 1024 * 1024])
        records.append((array.shape, array.dtype.str, digest.digest()))
    if cancel_check is not None:
        cancel_check()
    return tuple(records)
