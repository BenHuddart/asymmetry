"""Timing controls consume shared core resolution and cached raw worker results."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from PySide6.QtCore import QSignalBlocker

from asymmetry.core.data.bin_numbers import display_bin_number, internal_bin_index
from asymmetry.core.data.dataset import Run
from asymmetry.core.instruments.source import source_for_run
from asymmetry.core.io.periods import (
    acquired_period_histograms,
    held_period_histograms,
    histogram_grouping_facts,
    period_acquisition_owner,
    select_period_grouping,
    selected_period_index,
)
from asymmetry.core.project.grouping_timing import retained_override_clock
from asymmetry.core.project.profiles import T0Policy, run_file_good_window
from asymmetry.core.transform.constituent_counts import active_acquisitions
from asymmetry.core.transform.corrections import reference_observation_metadata
from asymmetry.core.transform.grouping import InvalidGroupingError, common_t0_for_groups
from asymmetry.core.transform.t0 import (
    EFFECTIVE_DETECTOR_T0_KEY,
    RunT0Search,
    T0Assessment,
    assess_t0,
    find_t0_for_run,
    resolve_selected_timing,
    selected_t0_diagnostics,
)
from asymmetry.gui.styles import tokens
from asymmetry.gui.tasks import check_task_cancelled
from asymmetry.gui.windows.grouping.channel_entries import shift_channel_entries
from asymmetry.gui.windows.grouping.preview_data import PreviewPulseCheck

_T0_STRATEGY_LABELS = {"prompt_peak": "prompt peak", "pulse_edge": "pulse-edge midpoint"}


@dataclass(frozen=True)
class _FileGoodWindowDisplay:
    """Bounds shown by the controls, including an explicitly labelled fallback."""

    bounds: tuple[int, int]
    unavailable: bool = False


class TimingControls:
    """Grouping dialog timing presentation; acquisition and selection resolve in core."""

    def _t0_preview_run(self, period_mode: str | None = None) -> Run:
        """Read selected acquired timing without copying count arrays."""
        run = self._run
        index = selected_period_index(run.grouping, period_mode or self._current_period_mode())
        if index is None:
            return (
                replace(run, metadata=dict(run.metadata, raw_period_histograms_available=False))
                if "period_reduced" in run.grouping and "period_histograms" not in run.grouping
                else run
            )
        histograms = held_period_histograms(run.histograms, run.grouping, index)
        owner = period_acquisition_owner(run, index)
        return replace(
            run,
            histograms=histograms,
            instrument_choice=owner.instrument_choice,
            source_assessment=owner.source_assessment,
            source_binding=owner.source_binding,
            metadata=dict(
                run.metadata,
                raw_period_histograms_available=acquired_period_histograms(run.grouping, index)
                is not None,
            ),
            grouping=histogram_grouping_facts(
                histograms, select_period_grouping(run.grouping, index)
            ),
        )

    def _override_t0_policy(self, grouping: dict) -> T0Policy:
        """Interpret a legacy scalar anchor against the selected acquired clock."""
        policy = grouping.get("t0_policy")
        if policy is None and grouping.get("t0_bin") is not None:
            return T0Policy.from_legacy_value(
                self._default_t0_bin(grouping, self._max_bin_index_for_reference_dataset()),
                self._timing_base_for_preview_run(),
            )
        return T0Policy.from_dict(policy)

    def _retained_override_clock(self, grouping: dict | None = None) -> dict:
        if (
            self._editing_target() == "profile"
            or EFFECTIVE_DETECTOR_T0_KEY not in self._run.grouping
        ):
            return {}
        if grouping is None:
            grouping = self._t0_assessment_grouping(
                excluded=self._exclusion_payload()["excluded_detectors"]
            )
        return retained_override_clock(
            self._run.grouping,
            {
                "t0_bin": self._effective_t0_for_preview_run(),
                "t0_policy": {"mode": self._current_t0_mode()},
                "period_mode": self._current_period_mode(),
                **grouping,
            },
            source_policy=self._override_t0_policy(self._run.grouping),
        )

    def _good_window_grouping(self, *, inspect_file: bool = False) -> dict[str, Any]:
        """Map the live selected channels using acquired facts and cached timing."""
        run = self._t0_preview_run()
        run_grouping = run.grouping
        grouping: dict[str, Any] = {
            "groups": {
                gid: shift_channel_entries(values, 1) for gid, values in self._groups.items()
            },
            **self._selected_pair_payload(),
        } | self._exclusion_payload()
        for key in (
            "detector_t0_bins",
            "detector_first_good_bins",
            "detector_last_good_bins",
            "first_good_bin",
            "last_good_bin",
        ):
            if key in run_grouping:
                grouping[key] = run_grouping[key]
        for key in ("t0_source", "detector_t0_sources"):
            if key in run_grouping:
                grouping[key] = run_grouping[key]
        if clock := self._retained_override_clock(grouping):
            return grouping | clock | {"t0_bin": self._effective_t0_for_preview_run()}
        try:
            resolve_selected_timing(
                run.histograms,
                grouping,
                reference_observation_metadata(run),
                mode=self._current_t0_mode(),
                offset_bins=internal_bin_index(self._t0_spin.value(), self._bin_index_base())
                - self._timing_base_for_preview_run()
                if self._current_t0_mode() == "manual"
                else 0,
                search_provider=self._cached_t0_search,
            )
        except ValueError as exc:
            # An unavailable F/B pair has no aligned analysis window. Inspect
            # the acquired channels' file limits without changing the draft.
            if inspect_file and isinstance(exc, InvalidGroupingError):
                grouping.pop("groups")
            grouping.pop(EFFECTIVE_DETECTOR_T0_KEY, None)

        return grouping

    def _file_good_window_for_preview_run(self) -> _FileGoodWindowDisplay:
        """Display acquired bounds even when no common aligned file window exists."""
        run = self._t0_preview_run()
        stored = (
            run.grouping.get("first_good_bin", 0),
            run.grouping.get("last_good_bin", run.histograms[0].n_bins - 1),
        )
        if len(self._selected_pair_payload()) < 2:
            return _FileGoodWindowDisplay(stored)
        try:
            bounds = run_file_good_window(
                run,
                self._good_window_grouping(inspect_file=True),
                common_t0_bin=self._effective_t0_for_preview_run(),
            )
        except ValueError:
            return _FileGoodWindowDisplay(stored, unavailable=True)
        if bounds[0] > bounds[1]:
            return _FileGoodWindowDisplay(stored, unavailable=True)
        return _FileGoodWindowDisplay(bounds)

    def _refresh_good_window_line(self) -> None:
        """Display the signed offset in μs and the mapped advisory file limits."""
        if self._run is None or not self._run.histograms:
            self._good_window_label.setText("")
            return
        offset = int(self._t_good_offset_spin.value())
        bin_width = float(self._run.histograms[0].bin_width)
        parts = [f"≈ {offset * bin_width:.3f} µs after t0"]
        window = self._file_good_window_for_preview_run()
        if window.unavailable:
            parts.append("File good-data window unavailable")
        elif self._current_good_window_mode() == "manual":
            first, last = window.bounds
            t0_bin = self._effective_t0_for_preview_run()
            last_number = display_bin_number(last, self._bin_index_base())
            parts.append(f"File: offset {first - t0_bin} · last bin {last_number}")
        text = " · ".join(parts)
        self._good_window_label.setText(text)
        self._good_window_label.set_hover_text(text)

    def _on_pair_changed(self) -> None:
        """Publish timing for the new pair before capturing the edited request."""
        self._refresh_timing_after_membership_edit()
        self._mark_dirty()
        self._refresh_preset_selection()
        self._refresh_preview()

    def _on_exclusions_edited(self) -> None:
        """Keep the shared draft's last parsed membership as the timing baseline."""
        if self._suppress_dirty:
            return
        if self._editing_target() == "profile":
            excluded = self._current_excluded_detectors(show_warning=False)
            if excluded is None:
                return
            self._draft.excluded_detectors = excluded
        self._mark_dirty()

    def _refresh_timing_after_membership_edit(self) -> None:
        """Resolve selected anchors and window support, retaining authored edits."""
        self._apply_t0_mode_to_controls()
        self._seed_good_window_mode_from_draft()

    def _common_t0_for_preview_run(
        self, detector_t0_bins: list[int] | None, *, period_mode: str | None = None
    ) -> int:
        """Resolve the selected period's anchor over live, non-excluded groups.

        With unavailable membership, the acquired maximum remains the editing
        base while the requested reduction stays unavailable."""
        if self._run is None or not self._run.histograms:
            return 0
        run = self._t0_preview_run(period_mode)
        try:
            forward_idx = self._filtered_group_indices(int(self._forward_combo.currentData() or 1))
            backward_idx = self._filtered_group_indices(
                int(self._backward_combo.currentData() or 2)
            )
        except InvalidGroupingError:
            return common_t0_for_groups(
                run.histograms,
                list(range(len(run.histograms))),
                detector_t0_bins=detector_t0_bins,
            )
        return common_t0_for_groups(
            run.histograms, forward_idx, backward_idx, detector_t0_bins=detector_t0_bins
        )

    def _detected_common_t0_for_preview_run(self, search: RunT0Search) -> int:
        """Align detected per-detector anchors over the live selected groups."""
        run = self._t0_preview_run()
        grouping = self._t0_assessment_grouping()
        resolve_selected_timing(
            run.histograms,
            grouping,
            reference_observation_metadata(run),
            mode="auto_detect",
            search=search,
        )
        return int(grouping["t0_bin"])

    def _seed_t0_spin_from_preview(self) -> None:
        """Show the acquired selected anchor while retaining unresolved raw data."""
        self._set_t0_spin_bin(self._timing_base_for_preview_run())

    def _timing_base_for_preview_run(self, period_mode: str | None = None) -> int:
        """Resolve the file/fallback base independently of an authored manual offset."""
        run = self._t0_preview_run(period_mode)
        grouping = (
            dict(
                run.grouping,
                groups={
                    gid: shift_channel_entries(values, 1) for gid, values in self._groups.items()
                },
                forward_group=int(self._forward_combo.currentData() or 1),
                backward_group=int(self._backward_combo.currentData() or 2),
            )
            | self._exclusion_payload()
        )
        try:
            resolve_selected_timing(
                run.histograms,
                grouping,
                reference_observation_metadata(run),
                search_provider=partial(
                    self._cached_t0_search,
                    acquisition_key=self._raw_timing_key(
                        run.histograms, reference_observation_metadata(run)
                    ),
                ),
            )
        except ValueError:
            return self._common_t0_for_preview_run(None, period_mode=period_mode)
        return grouping["t0_bin"]

    def _cached_t0_search(
        self, histograms, metadata, *, acquisition_key=None, **options
    ) -> RunT0Search:
        """Only completed raw scans seed controls or previews on the GUI thread."""
        search = self._t0_search_cache.get(acquisition_key or self._t0_cache_key())
        if search is None:
            raise ValueError("Automatic t0 pending raw-channel search.")
        return search

    def _seed_t0_spin_from_detection(self) -> None:
        """Show selected own estimates only after the raw worker completes."""
        cached = self._t0_search_cache.get(self._t0_cache_key())
        if cached is None:
            self._schedule_t0_detection()
            return
        try:
            common = self._detected_common_t0_for_preview_run(cached)
        except ValueError:
            return
        self._set_t0_spin_bin(common)

    def _set_t0_spin_bin(self, consensus_t0: int) -> None:
        """Display a zero-based t0 in the file's bin-number convention."""
        blocked = self._t0_spin.blockSignals(True)
        try:
            self._t0_spin.setValue(display_bin_number(consensus_t0, self._bin_index_base()))
        finally:
            self._t0_spin.blockSignals(blocked)
        with QSignalBlocker(self._last_good_spin), QSignalBlocker(self._t_good_offset_spin):
            self._on_t0_changed()

    # -- the always-on file / detected / median Δ line --------------------

    def _raw_timing_key(self, histograms, metadata) -> tuple:
        """Acquired arrays are unchanged by editing; source facts and anchors may change."""
        return (
            id(self._run),
            metadata["source_assessment"],
            metadata.get("raw_period_histograms_available", True),
            tuple((id(hist.counts), hist.t0_bin, hist.bin_width) for hist in histograms),
        )

    def _t0_cache_key(self, period_mode: str | None = None) -> tuple:
        """Cache identity of the selected acquired period and strategy facts."""
        run = self._t0_preview_run(period_mode)
        return self._raw_timing_key(run.histograms, reference_observation_metadata(run))

    def _schedule_t0_detection(self) -> None:
        """Queue the preview run's detection unless it is cached or in flight."""
        if any(
            self._t0_cache_key(mode) not in self._t0_search_cache
            and self._t0_cache_key(mode) != self._t0_detection_key
            for mode in self._timing_period_modes()
        ):
            self._t0_detect_timer.start()

    def _timing_period_modes(self) -> tuple[str, ...]:
        """The acquisitions required by the current single or combined request."""
        mode = self._current_period_mode()
        return ("red", "green") if mode in ("green_minus_red", "green_plus_red") else (mode,)

    def _has_single_pulse_acquisition(self) -> bool:
        """A pulse peak requires the raw counts and bin axis of one acquisition."""
        mode = self._current_period_mode()
        if mode not in ("red", "green"):
            return False
        run = self._t0_preview_run()
        if (
            run.metadata.get("raw_period_histograms_available") is False
            or "combination" in run.metadata
        ):
            return False
        grouping = run.grouping
        target = grouping.get("period_mode", mode)
        if target != mode:
            return False
        if "period_inputs" in grouping:
            selected = active_acquisitions(dict(grouping, period_mode=target))
            return len(selected) == 1 and selected[0][2] == 1
        mapping = grouping.get("period_mapping")
        return mapping is None or list(mapping.values()).count(target) == 1

    def _preview_timing_searches(self, *, automatic: bool) -> dict[int, RunT0Search] | None:
        """Return available searches, or wait for timing required by this preview."""
        runs = {mode: self._t0_preview_run(mode) for mode in self._timing_period_modes()}
        searches = {
            int(mode == "green"): self._t0_search_cache.get(
                self._raw_timing_key(run.histograms, reference_observation_metadata(run))
            )
            for mode, run in runs.items()
        }
        if any(search is None for search in searches.values()) and (
            automatic
            or any(
                run.grouping.get("t0_source") == "missing"
                or "missing" in run.grouping.get("detector_t0_sources", [])
                for run in runs.values()
            )
            or (
                self._has_single_pulse_acquisition()
                and source_for_run(runs[self._current_period_mode()]).pulsed is True
            )
        ):
            return None
        return {index: search for index, search in searches.items() if search is not None}

    def _start_t0_detection(self) -> None:
        """Scan each required raw acquisition once through the existing task owner."""
        if self._t0_detection_key is not None:
            return
        pending = [
            mode
            for mode in self._timing_period_modes()
            if self._t0_cache_key(mode) not in self._t0_search_cache
        ]
        if not pending:
            return
        run = self._t0_preview_run(pending[0])
        self._t0_detection_key = self._t0_cache_key(pending[0])
        histograms, metadata = list(run.histograms), reference_observation_metadata(run)
        policy, displayed_t0 = self._current_t0_policy(), self._t0_spin.value()
        self._tasks.start(
            lambda worker: find_t0_for_run(
                histograms, metadata, cancel_check=partial(check_task_cancelled, worker)
            ),
            on_finished=partial(
                self._on_t0_detection_finished, policy=policy, displayed_t0=displayed_t0
            ),
            on_error=partial(self._on_t0_detection_error, policy=policy, displayed_t0=displayed_t0),
        )

    def _on_t0_detection_error(self, message: str, *, policy=None, displayed_t0=None) -> None:
        """Retire failed scans through the same current-acquisition barrier."""
        self._on_t0_detection_finished(
            RunT0Search([], 0, 0, "unknown", False, message),
            policy=policy,
            displayed_t0=displayed_t0,
        )

    def _on_t0_detection_finished(self, result: object, *, policy=None, displayed_t0=None) -> None:
        """Store a finished detection and repaint the line (GUI thread)."""
        key, self._t0_detection_key = self._t0_detection_key, None
        assert isinstance(result, RunT0Search)
        assert key is not None
        unchanged_manual = (
            policy is not None
            and policy.mode == "manual"
            and self._current_t0_mode() == "manual"
            and self._t0_spin.value() == displayed_t0
            and self._current_t0_policy().to_dict() == policy.to_dict()
        )
        self._t0_search_cache[key] = result
        if key in {self._t0_cache_key(mode) for mode in self._timing_period_modes()}:
            if not self._retained_override_clock():
                if self._current_t0_mode() == "auto_detect":
                    self._seed_t0_spin_from_detection()
                elif self._current_t0_mode() == "from_file":
                    self._seed_t0_spin_from_preview()
                elif unchanged_manual:
                    self._set_t0_spin_bin(
                        self._timing_base_for_preview_run() + int(policy.offset_bins or 0)
                    )
            self._refresh_preview()
        else:
            self._refresh_t0_line()

    def _t0_assessment_grouping(self, *, excluded: list[Any] | None = None) -> dict[str, Any]:
        """Compare live groups with the selected period's acquired t0.

        Effective policy overrides cannot move the file baseline. Display-base
        bin numbers and live good-window controls keep the verdict in the
        coordinates of the edited request."""
        run_grouping = self._t0_preview_run().grouping
        grouping: dict[str, Any] = {
            "groups": {
                gid: shift_channel_entries(values, 1) for gid, values in self._groups.items()
            },
            "forward_group": int(self._forward_combo.currentData() or 1),
            "backward_group": int(self._backward_combo.currentData() or 2),
            "bin_index_base": self._bin_index_base(),
            "first_good_bin": self._resolve_good_bin_limits_from_controls()[2],
            "excluded_detectors": self._parse_excluded_detectors()
            if excluded is None
            else excluded,
        }
        if run_grouping.get("t0_source") is not None:
            grouping["t0_source"] = run_grouping["t0_source"]
        return grouping

    def _current_t0_verdict(self, *, grouping: dict[str, Any] | None = None) -> T0Assessment:
        """Assess current timing with the preview generation's pulse peak."""
        return assess_t0(
            self._t0_preview_run().histograms,
            self._t0_assessment_grouping() if grouping is None else grouping,
            self._t0_search_cache.get(self._t0_cache_key()),
            pulse_peak_bin=self._preview_pane.pulse_peak_bin,
        )

    def _preview_pulse_check(self) -> PreviewPulseCheck | None:
        """Snapshot raw counts on the selected acquisition's effective anchor grid."""
        if not self._has_single_pulse_acquisition():
            return None
        search = self._t0_search_cache.get(self._t0_cache_key())
        if search is None or not search.ok or search.strategy != "pulse_edge":
            return None
        run = self._t0_preview_run()
        if run.grouping.get("t0_source") == "missing":
            return None
        grouping = self._good_window_grouping()
        if "t0_bin" not in grouping:
            return None
        return PreviewPulseCheck(list(run.histograms), grouping, search)

    def _on_preview_changed(self) -> None:
        """Refresh the verdict and Apply gate from the same current preview."""
        self._refresh_t0_line()
        self._update_apply_enabled()

    def _refresh_t0_line(self) -> None:
        """Repaint the t0 summary line, its tooltip, and the verdict button.

        Reads only the cached background scan and :func:`assess_t0`
        (O(detectors)) so per-edit refreshes stay fast. ``File`` and
        ``Detected`` are the common alignment anchors (maximum over selected
        detectors, shown in the run's display bin base), whereas ``Median Δ``
        and the tooltip's ``spread`` are the median and range of the
        per-detector ``detected − file`` shifts in bins. Those two summaries
        can differ when detector shifts are not uniform across the pair.
        """
        if self._run is None or not self._run.histograms:
            self._t0_detected_label.setText("")
            self._t0_detected_label.set_hover_text("")
            self._t0_verdict_button.hide()
            return
        self._schedule_t0_detection()
        search = self._t0_search_cache.get(self._t0_cache_key())
        self._find_t0_btn.setEnabled(self._current_t0_mode() == "manual" and search is not None)
        try:
            excluded = self._parse_excluded_detectors()
        except ValueError:
            self._t0_detected_label.setText("")
            self._t0_detected_label.set_hover_text("")
            self._t0_verdict_menu.clear()
            self._t0_verdict_button.hide()
            return
        grouping = self._t0_assessment_grouping(excluded=excluded)
        verdict = self._current_t0_verdict(grouping=grouping)

        base = self._bin_index_base()
        file_common = self._file_common_t0_for_preview_run()
        source = self._t0_preview_run().grouping.get("t0_source")
        has_file_anchor = source not in ("detected", "missing")
        show_shift = has_file_anchor and verdict.delta_bins is not None
        if not has_file_anchor:
            file_part = "File none"
        else:
            file_part = f"File bin {display_bin_number(file_common, base)}"
        method_detail: str | None = None
        if search is None:
            detected_part = "Detected …"
        elif not search.ok:
            detected_part = "Detected unavailable"
        else:
            try:
                detected = self._detected_common_t0_for_preview_run(search)
            except ValueError as exc:
                detected_part = f"Detected unavailable ({exc})"
            else:
                strategy = _T0_STRATEGY_LABELS[search.strategy]
                number = display_bin_number(detected, base)
                detected_part = f"Detected bin {number}"
                if show_shift:
                    spread = selected_t0_diagnostics(
                        self._t0_preview_run().histograms, grouping, search
                    )[1]
                    unit = "bin" if spread == 1 else "bins"
                    method_detail = f"Method: {strategy} · spread {spread} {unit}"
                else:
                    method_detail = f"Method: {strategy}"
        parts = [file_part, detected_part]
        if show_shift:
            parts.append(f"Median Δ {verdict.delta_bins:+d}")
        text = " · ".join(parts)
        hover_lines = [text]
        if method_detail is not None:
            hover_lines.append(method_detail)
        hover_lines.append(
            "File and Detected are common alignment anchors (maximum across selected detectors)."
        )
        if show_shift:
            hover_lines.append(
                "Median Δ is the median shift across detectors, "
                "rounded to the nearest whole bin (detected − file)."
            )
        # Always set hover text on the ElidedLabel so the detection method,
        # spread, and anchor/median explanation remain available on hover even
        # when the compact summary fits without elision.
        self._t0_detected_label.setText(text)
        self._t0_detected_label.set_hover_text("\n".join(hover_lines))
        color = {"error": tokens.ERROR, "warn": tokens.WARN}.get(verdict.level, tokens.TEXT_MUTED)
        self._t0_detected_label.set_pen_color(color)
        self._refresh_t0_verdict_button(verdict)

    def _refresh_t0_verdict_button(self, verdict: T0Assessment) -> None:
        """Show (or hide) the ⚠ button carrying the verdict messages.

        Hidden at level ``ok`` — a clean run says nothing. Otherwise the button
        is tinted by severity and holds every message twice over: in the tooltip,
        for a hover, and as *disabled* menu entries, so a click parks them on
        screen to be read while nothing about them is clickable.
        """
        self._t0_verdict_menu.clear()
        if verdict.level == "ok":
            self._t0_verdict_button.hide()
            return
        tint = tokens.ERROR if verdict.level == "error" else tokens.WARN
        self._t0_verdict_button.setStyleSheet(f"color: {tint};")
        self._t0_verdict_button.setToolTip("\n".join(verdict.messages))
        for message in verdict.messages:
            self._t0_verdict_menu.addAction(message).setEnabled(False)
        self._t0_verdict_button.show()
