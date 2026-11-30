"""Reduction caches key scientific inputs and isolate mutable returned arrays.

Wired GUI tests pin computation counts, worker execution and captured reference sources.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

from asymmetry.core.fourier import fourier_grouping_digest
from asymmetry.core.transform import EFFECTIVE_DETECTOR_T0_KEY
from asymmetry.gui.utils.reduction_cache import ReductionCache

# The wired tests construct a MainWindow; mark the whole module GUI so CI routes
# it to the GUI shards (the pure cache-class tests are cheap and ride along).
pytestmark = pytest.mark.gui


class _FakeRun:
    """A weakly-referenceable stand-in for a Run (``object()`` is not)."""


def _arr(n_floats: int) -> np.ndarray:
    return np.ones(n_floats, dtype=np.float64)


def _nbytes(a: np.ndarray) -> int:
    return int(a.nbytes)


class TestReductionCacheClass:
    def test_same_key_computes_once_changed_key_recomputes(self) -> None:
        cache = ReductionCache()
        run = _FakeRun()
        calls = {"n": 0}

        def compute() -> np.ndarray:
            calls["n"] += 1
            return _arr(4)

        cache.get_or_compute(run, "k", (1,), compute, _nbytes)
        cache.get_or_compute(run, "k", (1,), compute, _nbytes)
        assert calls["n"] == 1
        assert cache.hits == 1 and cache.misses == 1

        cache.get_or_compute(run, "k", (2,), compute, _nbytes)
        assert calls["n"] == 2
        assert cache.misses == 2

    def test_byte_budget_evicts_lru(self) -> None:
        # Three distinct runs (so the per-(run,kind) cap never fires); each entry
        # is 400 bytes, budget 1000 → the third insert evicts the LRU first.
        cache = ReductionCache(budget_bytes=1000)
        runs = [_FakeRun() for _ in range(3)]
        for run in runs:
            cache.get_or_compute(run, "k", (0,), lambda: _arr(50), _nbytes)
        assert len(cache) == 2
        # runs[0] is the least-recently-used and must be gone.
        recomputed = {"n": 0}

        def compute() -> np.ndarray:
            recomputed["n"] += 1
            return _arr(50)

        cache.get_or_compute(runs[0], "k", (0,), compute, _nbytes)
        assert recomputed["n"] == 1  # it was evicted, so this is a miss

    def test_oversized_single_entry_bypasses_cache(self) -> None:
        cache = ReductionCache(budget_bytes=100)
        run = _FakeRun()
        result = cache.get_or_compute(run, "k", (0,), lambda: _arr(1000), _nbytes)
        assert result is not None and result.size == 1000
        assert len(cache) == 0  # not stored

    def test_none_result_not_cached_and_nbytes_not_called(self) -> None:
        cache = ReductionCache()
        run = _FakeRun()

        def boom(_value: object) -> int:  # pragma: no cover - must never run
            raise AssertionError("nbytes called on a None result")

        assert cache.get_or_compute(run, "k", (0,), lambda: None, boom) is None
        assert len(cache) == 0

    def test_weakref_lifetime_drops_entries_on_gc(self) -> None:
        cache = ReductionCache()
        run = _FakeRun()
        cache.get_or_compute(run, "k", (0,), lambda: _arr(4), _nbytes)
        assert len(cache) == 1
        del run
        gc.collect()
        assert len(cache) == 0

    def test_per_run_kind_cap_of_two(self) -> None:
        cache = ReductionCache()  # generous budget
        run = _FakeRun()
        for i in range(3):
            cache.get_or_compute(run, "k", (i,), lambda: _arr(4), _nbytes)
        # A third entry for the same (run, kind) evicts the oldest → cap 2.
        assert len(cache) == 2
        # A different kind on the same run is tracked separately.
        cache.get_or_compute(run, "other", (0,), lambda: _arr(4), _nbytes)
        assert len(cache) == 3

    def test_invalidate_run_and_clear(self) -> None:
        cache = ReductionCache()
        run_a, run_b = _FakeRun(), _FakeRun()
        cache.get_or_compute(run_a, "k", (0,), lambda: _arr(4), _nbytes)
        cache.get_or_compute(run_b, "k", (0,), lambda: _arr(4), _nbytes)
        cache.invalidate_run(run_a)
        assert len(cache) == 1  # only run_b remains
        cache.clear()
        assert len(cache) == 0


# ── Wired call-site tests (require a MainWindow) ───────────────────────────

pyside6 = pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # type: ignore  # noqa: E402
from PySide6.QtWidgets import QApplication  # type: ignore  # noqa: E402

import asymmetry.gui.mainwindow as mw_module  # noqa: E402
import asymmetry.gui.utils.grouped_display as grouped_display  # noqa: E402
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402

BIN_WIDTH_US = 0.016


@pytest.fixture
def mainwindow(qapp: QApplication) -> MainWindow:
    settings = QSettings()
    settings.setValue(mw_module._UI_SCALE_SETTINGS_KEY, 1.0)
    return MainWindow()


def _multi_group_dataset(
    n_groups: int = 2,
    *,
    n: int = 400,
    grouping_extra: dict | None = None,
    run_number: int = 4242,
) -> MuonDataset:
    """A run with one histogram per group and a fixed-binning grouping."""
    rng = np.random.default_rng(7)
    histograms = [
        Histogram(counts=rng.poisson(500.0, n).astype(float), bin_width=BIN_WIDTH_US, t0_bin=0)
        for _ in range(n_groups)
    ]
    grouping = {
        "groups": {gid: [gid] for gid in range(1, n_groups + 1)},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "t0_bin": 0,
        "first_good_bin": 0,
        "last_good_bin": n - 1,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "background_correction": False,
    }
    if grouping_extra:
        grouping.update(grouping_extra)
    run = Run(
        run_number=run_number,
        histograms=histograms,
        metadata={"run_number": run_number},
        grouping=grouping,
    )
    from asymmetry.core.transform.preparation import histogram_observation

    return MuonDataset(
        histogram_observation=histogram_observation(run),
        time=np.arange(n, dtype=float) * BIN_WIDTH_US,
        asymmetry=np.zeros(n),
        error=np.ones(n),
        metadata={"run_number": run_number},
        run=run,
    )


def rebunch_current_operation(window, dataset, factor):
    """Supply an explicit current histogram operation to the toolbar boundary."""
    from asymmetry.core.transform.preparation import (
        histogram_observation,
        prepare_histogram_asymmetry,
    )

    reference = (
        window._resolve_background_reference(dataset.run.grouping)
        if dataset.run.grouping.get("background_correction")
        and dataset.run.grouping.get("background_mode") == "reference_run"
        else None
    )
    reduced = prepare_histogram_asymmetry(dataset.run, merge=1, facility=None, reference=reference)
    dataset.time, dataset.asymmetry, dataset.error = reduced.time, reduced.asymmetry, reduced.error
    dataset.histogram_observation = histogram_observation(dataset.run, reference=reference)
    result = window._counts_first_rebunched_dataset(dataset, factor)
    return result.time, result.asymmetry, result.error


def _count_builds(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Patch the grouped-count build to count invocations."""
    original = grouped_display.build_grouped_time_domain_datasets
    calls = {"n": 0}

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(grouped_display, "build_grouped_time_domain_datasets", counting)
    return calls


def _count_reduces(mw: MainWindow) -> dict[str, int]:
    """Count actual rebunch computations rather than repeated cache probes."""
    original = mw._reduction_cache.get_or_compute
    calls = {"n": 0}

    def counting(run, namespace, key, compute, nbytes):
        def reduction():
            calls["n"] += 1
            return compute()

        return original(
            run, namespace, key, reduction if namespace == "rebunch" else compute, nbytes
        )

    mw._reduction_cache.get_or_compute = counting
    return calls


class TestWiredCallSites:
    # ── grouped time-domain build ─────────────────────────────────────

    def test_grouped_td_reuses_then_rebuilds_on_digest_change(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _count_builds(monkeypatch)
        dataset = _multi_group_dataset()

        first = mainwindow._grouped_time_domain_display_datasets(dataset)
        second = mainwindow._grouped_time_domain_display_datasets(dataset)
        assert calls["n"] == 1  # second served from cache
        assert len(first) == len(second) == 2

        # A digest-covered edit (good-bin window) forces a rebuild.
        dataset.run.grouping["first_good_bin"] = 5
        mainwindow._grouped_time_domain_display_datasets(dataset)
        assert calls["n"] == 2

    def test_grouped_td_recomputes_on_included_groups_change(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _count_builds(monkeypatch)
        dataset = _multi_group_dataset(n_groups=3)
        run = dataset.run
        run.grouping["included_groups"] = {1: True, 2: True, 3: True}

        digest_before = fourier_grouping_digest(run)
        first = mainwindow._grouped_time_domain_display_datasets(dataset)
        assert len(first) == 3

        run.grouping["included_groups"] = {1: True, 2: True, 3: False}
        # included_groups is not in the digest — proving the key must carry it.
        assert fourier_grouping_digest(run) == digest_before
        second = mainwindow._grouped_time_domain_display_datasets(dataset)
        assert calls["n"] == 2  # recomputed
        assert len(second) == 2

    def test_grouped_td_recomputes_on_good_frames_change(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _count_builds(monkeypatch)
        dataset = _multi_group_dataset(grouping_extra={"good_frames": 1000.0})
        run = dataset.run
        digest_before = fourier_grouping_digest(run)

        mainwindow._grouped_time_domain_display_datasets(dataset)
        run.grouping["good_frames"] = 2000.0
        assert fourier_grouping_digest(run) == digest_before  # digest-invisible
        mainwindow._grouped_time_domain_display_datasets(dataset)
        assert calls["n"] == 2

    def test_grouped_td_copies_on_handout(self, mainwindow: MainWindow) -> None:
        dataset = _multi_group_dataset()
        first = mainwindow._grouped_time_domain_display_datasets(dataset)
        baseline = float(first[0].asymmetry[0])
        first[0].asymmetry[0] += 1234.0  # mutate a handed-out result
        second = mainwindow._grouped_time_domain_display_datasets(dataset)
        assert float(second[0].asymmetry[0]) == pytest.approx(baseline)

    # ── counts-first rebunch ──────────────────────────────────────────

    def test_rebunch_reuses_then_recomputes_on_digest_change(self, mainwindow: MainWindow) -> None:
        calls = _count_reduces(mainwindow)
        dataset = _multi_group_dataset()

        rebunch_current_operation(mainwindow, dataset, 2)
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 1  # cached

        # Different display factor is a different recipe.
        rebunch_current_operation(mainwindow, dataset, 4)
        assert calls["n"] == 2

        # A digest-covered edit re-reduces.
        dataset.run.grouping["last_good_bin"] = 300
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 3

    def test_rebunch_recomputes_on_alpha_change(self, mainwindow: MainWindow) -> None:
        calls = _count_reduces(mainwindow)
        dataset = _multi_group_dataset()
        run = dataset.run
        digest_before = fourier_grouping_digest(run)

        rebunch_current_operation(mainwindow, dataset, 2)
        run.grouping["alpha"] = 1.7
        assert fourier_grouping_digest(run) == digest_before  # alpha not digested
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 2

    def test_rebunch_recomputes_on_detector_t0_override_change(
        self, mainwindow: MainWindow
    ) -> None:
        calls = _count_reduces(mainwindow)
        dataset = _multi_group_dataset()
        run = dataset.run
        run.grouping[EFFECTIVE_DETECTOR_T0_KEY] = [0, 0]
        digest_before = fourier_grouping_digest(run)

        rebunch_current_operation(mainwindow, dataset, 2)
        run.grouping[EFFECTIVE_DETECTOR_T0_KEY] = [1, 1]
        assert fourier_grouping_digest(run) == digest_before  # overrides not digested
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 2

    def test_rebunch_recomputes_on_exact_t0_change(self, mainwindow: MainWindow) -> None:
        """A T0Policy can move ``t0_time_us`` alone; the axis moves with it (D4)."""
        calls = _count_reduces(mainwindow)
        dataset = _multi_group_dataset()
        run = dataset.run
        run.grouping["t0_time_us"] = 0.0805
        digest_before = fourier_grouping_digest(run)

        rebunch_current_operation(mainwindow, dataset, 2)
        run.grouping["t0_time_us"] = 0.0965
        # Unlike the gaps above, this one *is* digested — the cache key moves.
        assert fourier_grouping_digest(run) != digest_before
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 2

    def test_rebunch_recomputes_on_good_frames_change(self, mainwindow: MainWindow) -> None:
        calls = _count_reduces(mainwindow)
        dataset = _multi_group_dataset(grouping_extra={"good_frames": 1000.0})
        run = dataset.run
        digest_before = fourier_grouping_digest(run)

        rebunch_current_operation(mainwindow, dataset, 2)
        run.grouping["good_frames"] = 2000.0
        assert fourier_grouping_digest(run) == digest_before  # good_frames not digested
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 2

    def test_rebunch_recomputes_on_period_mode_change(self, mainwindow: MainWindow) -> None:
        calls = _count_reduces(mainwindow)
        dataset = _multi_group_dataset()
        run = dataset.run
        digest_before = fourier_grouping_digest(run)

        rebunch_current_operation(mainwindow, dataset, 2)
        run.grouping["period_mode"] = "green"
        assert fourier_grouping_digest(run) == digest_before  # period mode not digested
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 2

    def test_rebunch_copies_on_handout(self, mainwindow: MainWindow) -> None:
        dataset = _multi_group_dataset()
        first = rebunch_current_operation(mainwindow, dataset, 2)
        assert first is not None
        baseline = float(first[1][0])
        first[1][0] += 999.0  # mutate the handed-out asymmetry
        second = rebunch_current_operation(mainwindow, dataset, 2)
        assert second is not None
        assert float(second[1][0]) == pytest.approx(baseline)

    def test_combined_dataset_replacement_computes_fresh(self, mainwindow: MainWindow) -> None:
        """``existing_dataset.run = new_run`` (co-add/combine) keys on the new run."""
        calls = _count_reduces(mainwindow)
        dataset = _multi_group_dataset()
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 1

        # Simulate _store_combined_reduction swapping in a new Run in place.
        replacement = _multi_group_dataset(run_number=9999).run
        dataset.run = replacement
        gc.collect()
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 2  # new run identity → fresh compute
        rebunch_current_operation(mainwindow, dataset, 2)
        assert calls["n"] == 2  # and the new run now caches

    def test_apply_grouping_settings_invalidates_run(self, mainwindow: MainWindow) -> None:
        """Group-label / metadata freshness leans on the belt-and-braces hook.

        ``group_names`` is not in the digest, so a rename is only guaranteed to
        refresh cached grouped-count datasets because the wholesale grouping
        rewrite calls ``invalidate_run``. Pin that it actually does.
        """
        dataset = _multi_group_dataset()
        seen: list[object] = []
        original = mainwindow._reduction_cache.invalidate_run

        def spy(run: object) -> None:
            seen.append(run)
            original(run)

        mainwindow._reduction_cache.invalidate_run = spy  # type: ignore[method-assign]
        mainwindow._apply_grouping_settings_to_dataset(dataset, dict(dataset.run.grouping))
        assert dataset.run in seen


class TestUserActionInvocationCounts:
    def test_dataset_ping_pong_in_groups_view_computes_each_run_once(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Selecting A, B, A in the Groups view builds A and B once each.

        The groups Domain button is disabled until a grouped-capable dataset
        is current, so run A is selected first (enabling it) and then the
        button click renders A in the Groups view for the first time — that
        click *is* the first of the three ping-pong renders. Selecting B
        renders B (new run -> cache miss); reselecting A hits the still-live
        per-run cache entry instead of rebuilding.
        """
        run_a = _multi_group_dataset(run_number=5101)
        run_b = _multi_group_dataset(run_number=5102)
        mainwindow._data_browser.add_dataset(run_a)
        mainwindow._data_browser.add_dataset(run_b)

        mainwindow._data_browser.select_runs({5101})
        assert mainwindow._domain_buttons_by_token["groups"].isEnabled()

        calls = _count_builds(monkeypatch)

        mainwindow._domain_buttons_by_token["groups"].click()  # render A (1st)
        assert mainwindow._plot_workspace.active_view() == "groups"
        mainwindow._data_browser.select_runs({5102})  # render B
        mainwindow._data_browser.select_runs({5101})  # render A again (cache hit)

        assert calls["n"] == 2

    def test_single_render_with_bunch_factor_reduces_exactly_once(
        self, mainwindow: MainWindow
    ) -> None:
        """Repeated probes of one acquisition-bin reduction share one computation.

        Hit/miss counters prove the render exercised and deduplicated the
        probes, including fit-range seeding on the first render.
        """
        dataset = _multi_group_dataset(run_number=5201, n=1200)
        mainwindow._data_browser.add_dataset(dataset)
        mainwindow._plot_panel.set_bunch_factor(3, emit_signal=False)  # pre-armed; no-op redraw

        calls = _count_reduces(mainwindow)
        misses_before = mainwindow._reduction_cache.misses
        hits_before = mainwindow._reduction_cache.hits

        mainwindow._data_browser.select_runs({5201})  # the one render
        assert mainwindow._plot_workspace.active_view() == "fb_asymmetry"

        assert calls["n"] == 1
        assert mainwindow._reduction_cache.misses - misses_before == 1
        assert mainwindow._reduction_cache.hits - hits_before >= 1

    def test_grouping_edit_invalidates_cached_groups_view_build(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A digest-covered grouping edit forces the next selection to rebuild.

        Mirrors ``test_grouped_td_reuses_then_rebuilds_on_digest_change``
        above but through the real selection path: the run's grouping is
        mutated directly (as the grouping dialog would leave it after
        ``_apply_grouping_settings_to_dataset`` writes ``first_good_bin``),
        then the same run is reselected. ``select_runs`` on an already-
        selected run still fires ``_on_selection_changed`` (it calls it
        unconditionally after restoring the selection, not only on a Qt-
        detected change), so "reselect" reliably triggers a fresh render.
        """
        dataset = _multi_group_dataset(run_number=5301)
        mainwindow._data_browser.add_dataset(dataset)
        mainwindow._data_browser.select_runs({5301})

        calls = _count_builds(monkeypatch)
        mainwindow._domain_buttons_by_token["groups"].click()
        assert calls["n"] == 1

        dataset.run.grouping["first_good_bin"] = 5
        mainwindow._data_browser.select_runs({5301})  # reselect after the edit

        assert calls["n"] == 2

    def test_view_toggle_ping_pong_caches_both_kinds(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Groups -> Raw counts -> Groups builds each representation once.

        Groups (lifetime-corrected) and Raw counts (uncorrected) key to two
        distinct cache entries for the same ``(run, "grouped_td")`` bucket;
        the per-``(run, kind)`` cap is 2 (``TestReductionCacheClass
        .test_per_run_kind_cap_of_two``), so both stay resident and the
        third leg — back to Groups — is a hit rather than an eviction-forced
        rebuild.
        """
        dataset = _multi_group_dataset(run_number=5401)
        mainwindow._data_browser.add_dataset(dataset)
        mainwindow._data_browser.select_runs({5401})

        calls = _count_builds(monkeypatch)

        mainwindow._domain_buttons_by_token["groups"].click()
        assert mainwindow._plot_workspace.active_view() == "groups"
        assert calls["n"] == 1

        mainwindow._raw_counts_action.trigger()
        assert mainwindow._plot_workspace.active_view() == "raw_counts"
        assert calls["n"] == 2

        mainwindow._raw_counts_action.trigger()
        assert mainwindow._plot_workspace.active_view() == "groups"
        assert calls["n"] == 2  # cache hit, not a third build


def test_rebunch_keys_each_periods_exposure(mainwindow):
    calls = _count_reduces(mainwindow)
    dataset = _multi_group_dataset()
    run = dataset.run
    run.grouping.update(
        period_mode="green_minus_red",
        period_histograms=[run.histograms, run.histograms],
        period_good_frames=[1e8, 2e8],
        period_dead_time_us=[[0.01] * len(run.histograms), [0.02] * len(run.histograms)],
        deadtime_correction=True,
        deadtime_mode="file",
    )
    first = rebunch_current_operation(mainwindow, dataset, 2)
    run.grouping["period_good_frames"][1] = 3e8
    second = rebunch_current_operation(mainwindow, dataset, 2)
    assert calls["n"] == 2
    assert not np.array_equal(first[1], second[1])


def test_large_histogram_fingerprint_runs_off_thread_with_modal_wait(qapp):
    import threading

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QWidget

    from asymmetry.gui.utils import reduction_cache

    parent = QWidget()
    parent.show()
    histogram = Histogram(np.arange(20000, dtype=float), 0.1)
    original = reduction_cache.histogram_array_fingerprints
    threads, modal = [], []
    gui_thread = threading.get_ident()

    def scan(arrays, worker=None):
        threads.append(threading.get_ident())
        return original(arrays, worker)

    def inspect_modal():
        modal.append(QApplication.activeModalWidget().parent() is parent)

    QTimer.singleShot(0, inspect_modal)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reduction_cache, "histogram_array_fingerprints", scan)
        first = reduction_cache.histogram_content_key([histogram], parent)
    assert threads and all(thread != gui_thread for thread in threads)
    assert modal == [True]
    histogram.counts[-1] += 1
    assert reduction_cache.histogram_content_key([histogram], parent) != first
    parent.close()


@pytest.mark.parametrize("action", ["button", "escape", "reject", "close"])
def test_large_histogram_fingerprint_cancellation_does_not_return_a_key(qapp, monkeypatch, action):
    import time

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton, QWidget

    from asymmetry.gui.tasks import check_task_cancelled
    from asymmetry.gui.utils import reduction_cache

    parent = QWidget()
    parent.show()

    def wait_for_cancel(arrays, worker):
        while not worker.is_cancelled():
            time.sleep(0.001)
        check_task_cancelled(worker)

    def cancel():
        dialog = QApplication.activeModalWidget()
        if action == "button":
            dialog.findChild(QPushButton).click()
        elif action == "escape":
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        elif action == "reject":
            dialog.reject()
        else:
            dialog.close()
        assert dialog.isVisible()
        assert QApplication.activeModalWidget() is dialog

    monkeypatch.setattr(reduction_cache, "histogram_array_fingerprints", wait_for_cancel)
    QTimer.singleShot(0, cancel)
    assert reduction_cache.histogram_content_key([Histogram(np.zeros(20000), 0.1)], parent) is None
    parent.close()


def test_histogram_fingerprint_covers_layout_and_absent_variance(qapp):
    from asymmetry.gui.utils.reduction_cache import histogram_content_key

    values = np.arange(30, dtype=float)[::2]
    raw = Histogram(values, 0.1)
    baseline = histogram_content_key([raw], None)
    assert histogram_content_key([Histogram(values.copy(), 0.1)], None) == baseline
    values[-1] += 1
    assert histogram_content_key([raw], None) != baseline
    assert histogram_content_key(
        [Histogram(values, 0.1, count_variance=values)], None
    ) != histogram_content_key([raw], None)


def test_live_reference_timing_refreshes_warm_rebunch_and_spectral_request(mainwindow):
    from tests.core.test_reference_timing import timing_runs

    sample, reference = timing_runs()
    reference.grouping["t0_policy"] = {"mode": "manual", "offset_bins": 2}
    sample.grouping["background_run"] = {
        "run_number": 2,
        "source_file": reference.source_file,
        "period_number": 1,
    }
    datasets = [
        MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        for run in (sample, reference)
    ]
    for ds in datasets:
        mainwindow._data_browser.add_dataset(ds)
    first = rebunch_current_operation(mainwindow, datasets[0], 2)
    repeat = rebunch_current_operation(mainwindow, datasets[0], 2)
    np.testing.assert_array_equal(first[1], repeat[1])
    reference.grouping["t0_policy"]["offset_bins"] = 4
    mainwindow._invalidate_fft_after_regroup([2])
    assert sample.grouping["background_run"]["timing"] == {
        "t0_policy": {"mode": "manual", "offset_bins": 4},
        "source": {"pulsed": None, "reason": "absent", "origin": "metadata"},
    }
    second = rebunch_current_operation(mainwindow, datasets[0], 2)
    assert not np.array_equal(first[1], second[1])


def test_final_reference_auto_search_runs_on_worker_and_reuses_bound_cache(mainwindow, monkeypatch):
    from PySide6.QtCore import QThread

    from asymmetry.core.io.reference_selection import refresh_reference_timing_requests
    from asymmetry.core.transform import t0
    from tests.core.test_reference_timing import timing_runs

    sample, reference = timing_runs()
    reference.metadata["facility"] = "PSI"
    reference.grouping["t0_policy"] = {"mode": "auto_detect"}
    for h in reference.histograms:
        h.counts[6] = 1000
    sample.grouping["background_run"] = {
        "run_number": 2,
        "source_file": reference.source_file,
        "period_number": 1,
    }
    for run in (sample, reference):
        mainwindow._data_browser.add_dataset(
            MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        )
    original = t0.find_t0_for_run
    scans = []

    def scan(*args, **kwargs):
        assert QThread.currentThread() != mainwindow.thread()
        scans.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(t0, "find_t0_for_run", scan)
    datasets = mainwindow._data_browser.get_all_datasets()
    refresh_reference_timing_requests(datasets)
    first = mainwindow._resolve_background_reference(sample.grouping)
    assert first.timing.source.pulsed is False
    assert first.timing.source.origin == "metadata"
    second = mainwindow._resolve_background_reference(sample.grouping)
    assert len(scans) == 1
    assert first.resolved_timing.bins == second.resolved_timing.bins == (6, 6)
    reference.histograms[0].counts[16] = 2000
    third = mainwindow._resolve_background_reference(sample.grouping)
    assert len(scans) == 2
    assert third.resolved_timing.bins[0] == 16
    reference.metadata["facility"] = "ISIS"
    refresh_reference_timing_requests(datasets)
    retained = mainwindow._resolve_background_reference(sample.grouping)
    assert len(scans) == 2
    assert retained.timing.source == first.timing.source
    assert retained.resolved_timing.strategy == "prompt_peak"
    refresh_reference_timing_requests(datasets, changed_run_numbers=[2])
    fourth = mainwindow._resolve_background_reference(sample.grouping)
    assert len(scans) == 3
    assert fourth.timing.source.pulsed is True
    assert fourth.timing.source.origin == "metadata"
    assert fourth.resolved_timing.strategy == "pulse_edge"


def test_inactive_mapped_reference_does_not_block_unrelated_render_or_save(mainwindow):
    from tests.core.test_reference_timing import timing_runs

    sample, reference = timing_runs()
    sample.grouping.update(
        background_correction=False,
        background_run={
            "source_file": reference.source_file,
            "run_number": 2,
            "period_number": 1,
            "period_mapping": {"1": "red", "2": "green", "3": "red"},
        },
    )
    for run in (sample, reference):
        mainwindow._data_browser.add_dataset(
            MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        )
    plain = _multi_group_dataset()
    rebunch_current_operation(mainwindow, plain, 2)
    state = mainwindow.collect_project_state()
    assert len(state["datasets"]) == 2


@pytest.mark.parametrize("profile_owned", [False, True])
def test_save_captures_live_reference_timing_without_an_intermediate_reduction(
    mainwindow, tmp_path, profile_owned
):
    from copy import deepcopy

    from asymmetry.core.io import resolve_background_reference
    from asymmetry.core.io.nexus_writer import write_nexus_v1
    from asymmetry.core.project.profiles import (
        BackgroundPolicy,
        GroupingProfile,
        profile_fingerprint_for_run,
    )
    from asymmetry.core.project.schema import load_project, save_project
    from tests.core.test_reference_timing import timing_runs

    sample, reference = timing_runs()
    source = tmp_path / "reference.nxs"
    reference.source_file = str(source)
    reference.grouping["instrument"] = "reference"
    write_nexus_v1(reference, source)
    payload = {
        "run_number": 2,
        "source_file": str(source),
        "period_number": 1,
        "timing": {"t0_policy": {"mode": "manual", "offset_bins": 2}},
    }
    sample.grouping["background_run"] = deepcopy(payload)
    reference.grouping["t0_policy"] = {"mode": "manual", "offset_bins": 4}
    if profile_owned:
        mainwindow._grouping_profiles = [
            GroupingProfile(
                name="sample",
                fingerprint=profile_fingerprint_for_run(sample),
                groups={1: [1], 2: [2]},
                active=True,
                background_policy=BackgroundPolicy(
                    mode="reference_run", details={"background_run": deepcopy(payload)}
                ),
            )
        ]
    for run in (sample, reference):
        mainwindow._data_browser.add_dataset(
            MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        )
    path = tmp_path / "project.asymp"
    save_project(mainwindow.collect_project_state(), path)
    state = load_project(path)
    if profile_owned:
        saved = state["grouping_profiles"][0]["background_policy"]["details"]["background_run"]
    else:
        saved = next(ds for ds in state["datasets"] if ds["run_number"] == 1)["grouping_overrides"][
            "background_run"
        ]
    assert saved["timing"] == {
        "t0_policy": {"mode": "manual", "offset_bins": 4},
        "source": {"pulsed": None, "reason": "absent", "origin": "legacy:metadata"},
    }
    assert resolve_background_reference(saved).timing.offset_bins == 4


@pytest.mark.parametrize("operation", ["phase", "apodisation"])
def test_fourier_auxiliary_preparation_honours_cancellation(mainwindow, monkeypatch, operation):
    from asymmetry.gui.tasks import TaskCancelledError
    from tests.core.test_reference_timing import timing_runs

    sample, _ = timing_runs()
    dataset = MuonDataset(np.array([]), np.array([]), np.array([]), run=sample)

    def cancel():
        raise TaskCancelledError

    def prepare(*args, cancel_check=None):
        assert cancel_check is not None
        cancel_check()
        raise AssertionError("Cancelled timing preparation must not continue")

    monkeypatch.setattr(mw_module, "precompute_group_fourier_inputs", prepare)
    with pytest.raises(TaskCancelledError):
        if operation == "phase":
            mainwindow._estimate_group_fourier_phases(dataset, {}, cancel_check=cancel)
        else:
            mainwindow._compute_apodisation_suggestion(
                dataset, {}, [1, 2], None, cancel_check=cancel
            )


@pytest.mark.parametrize("operation", ["phase", "apodisation"])
def test_fourier_auxiliary_worker_cancellation_resets_ui(mainwindow, monkeypatch, operation):
    from asymmetry.gui.tasks import TaskCancelledError, TaskWorker

    dataset = _multi_group_dataset()
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._on_dataset_selected(dataset.run_number)
    worker = TaskWorker(lambda worker: None)
    worker.cancel()

    def prepare(*args, cancel_check=None):
        assert cancel_check is not None
        cancel_check()

    def start(task, **callbacks):
        with pytest.raises(TaskCancelledError):
            task(worker)
        callbacks["on_cancelled"]()

    monkeypatch.setattr(mw_module, "precompute_group_fourier_inputs", prepare)
    monkeypatch.setattr(mainwindow._tasks, "start", start)
    if operation == "phase":
        mainwindow._on_fill_fourier_phases()
        assert not mainwindow._fourier_phase_estimate_active
    else:
        mainwindow._on_suggest_apodisation()
        assert not mainwindow._fourier_apodisation_suggest_active
    assert "cancelled" in mainwindow.statusBar().currentMessage().lower()


@pytest.mark.parametrize("key", ["run_number", "legacy_run_number"])
def test_save_preserves_unusable_reference_numbers_for_editing(mainwindow, key):
    from tests.core.test_reference_timing import timing_runs

    sample, reference = timing_runs()
    sample.grouping["background_run"] = {key: "invalid"}
    for run in (sample, reference):
        mainwindow._data_browser.add_dataset(
            MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        )
    state = mainwindow.collect_project_state()
    saved = next(ds for ds in state["datasets"] if ds["run_number"] == 1)
    assert saved["grouping_overrides"]["background_run"] == {key: "invalid"}
    with pytest.raises(ValueError, match="invalid"):
        mainwindow._resolve_background_reference(sample.grouping)


@pytest.mark.parametrize("operation", ["phase", "apodisation"])
def test_fourier_auxiliary_cancellation_during_final_work_discards_result(
    mainwindow, monkeypatch, operation
):
    from asymmetry.gui.tasks import TaskCancelledError

    dataset = _multi_group_dataset()
    cancelled = False

    def check():
        if cancelled:
            raise TaskCancelledError

    def finish(*args, **kwargs):
        nonlocal cancelled
        cancelled = True
        return 0.0

    monkeypatch.setattr(mw_module, "precompute_group_fourier_inputs", lambda *a, **k: (None, 0))
    monkeypatch.setattr(mw_module, "build_group_signal_dataset", lambda *a, **k: dataset)
    with pytest.raises(TaskCancelledError):
        if operation == "phase":
            monkeypatch.setattr(mainwindow, "_fourier_group_names_for_dataset", lambda _: {1: "F"})
            monkeypatch.setattr(mainwindow, "_estimate_dataset_fourier_phase", finish)
            mainwindow._estimate_group_fourier_phases(dataset, {}, cancel_check=check)
        else:
            monkeypatch.setattr(
                mainwindow, "_resolve_fourier_phase_window_mhz", lambda *a, **k: (0.0, 1.0)
            )
            monkeypatch.setattr(mw_module, "suggest_matched_apodisation", finish)
            mainwindow._compute_apodisation_suggestion(dataset, {}, [1], None, cancel_check=check)


@pytest.mark.parametrize("mode", ["automatic", "manual"])
def test_reference_exposure_changes_refresh_warm_reduction_without_overwriting_manual(
    mainwindow, mode
):
    from asymmetry.core.transform.reference_scale import ReferenceExposure
    from tests.core.test_reference_timing import timing_runs

    sample, reference = timing_runs()
    sample.grouping["reference_exposure"] = ReferenceExposure(200, "user").to_dict()
    reference.grouping["reference_exposure"] = ReferenceExposure(100, "user").to_dict()
    scale_request = {"mode": mode} | ({"coefficient": 7} if mode == "manual" else {})
    sample.grouping["background_run"] = {
        "run_number": 2,
        "source_file": reference.source_file,
        "period_number": 1,
        "scale_request": scale_request,
    }
    datasets = [
        MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        for run in (sample, reference)
    ]
    for dataset in datasets:
        mainwindow._data_browser.add_dataset(dataset)
    first = rebunch_current_operation(mainwindow, datasets[0], 2)
    repeat = rebunch_current_operation(mainwindow, datasets[0], 2)
    np.testing.assert_array_equal(first[1], repeat[1])
    reference.grouping["reference_exposure"] = ReferenceExposure(50, "user").to_dict()
    second = rebunch_current_operation(mainwindow, datasets[0], 2)
    if mode == "automatic":
        assert not np.array_equal(first[1], second[1])
    else:
        np.testing.assert_array_equal(first[1], second[1])
    reference.grouping["t0_policy"] = {"mode": "manual", "offset_bins": 3}
    mainwindow._invalidate_fft_after_regroup([2])
    assert sample.grouping["background_run"]["scale_request"] == scale_request
    assert mainwindow._resolve_background_reference(sample.grouping).scale == (
        4 if mode == "automatic" else 7
    )


def test_live_reference_resolution_does_not_edit_submitted_observation(mainwindow):
    from copy import deepcopy

    from asymmetry.core.transform.preparation import (
        histogram_observation,
        prepare_histogram_asymmetry,
    )
    from tests.core.test_reference_timing import timing_runs

    sample, reference = timing_runs()
    sample.grouping["background_run"] = {
        "run_number": 2,
        "source_file": reference.source_file,
        "period_number": 1,
    }
    datasets = [
        MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        for run in (sample, reference)
    ]
    for dataset in datasets:
        mainwindow._data_browser.add_dataset(dataset)
    resolved = mainwindow._resolve_background_reference(sample.grouping)
    base = prepare_histogram_asymmetry(sample, merge=1, facility=None, reference=resolved)
    dataset = datasets[0]
    dataset.time, dataset.asymmetry, dataset.error = base.time, base.asymmetry, base.error
    dataset.histogram_observation = histogram_observation(sample, reference=resolved)
    before = deepcopy(dataset.histogram_observation.source.grouping["background_run"])
    identity = dataset.histogram_observation.identity
    reference.grouping["t0_policy"] = {"mode": "manual", "offset_bins": 4}
    result = mainwindow._counts_first_rebunched_dataset(dataset, 2)
    assert dataset.histogram_observation.source.grouping["background_run"] == before
    assert dataset.histogram_observation.identity == identity
    assert result.histogram_observation.reference.timing.request() == {
        "t0_policy": {"mode": "manual", "offset_bins": 4},
        "source": {"pulsed": None, "reason": "absent", "origin": "metadata"},
    }
