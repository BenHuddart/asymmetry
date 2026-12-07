"""Validated grouped counts and their aligned acquisition-bin coordinates."""

from __future__ import annotations

from dataclasses import InitVar, asdict, dataclass, replace
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from asymmetry.core.data.reduction_recipe import EffectiveReductionRecipe
from asymmetry.core.data.time_window import time_window_mask
from asymmetry.core.transform.corrections import CorrectionOutcomes
from asymmetry.core.transform.counting_noise import CountingNoise


def _bin_index(value: object, name: str, *, signed: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer bin index; got {value!r}.")
    if not signed and value < 0:
        raise ValueError(f"{name} must be non-negative; got {value}.")
    return int(value)


@dataclass(frozen=True)
class BinWindow:
    """Inclusive, zero-based window in aligned grouped-bin coordinates."""

    first: int
    last: int
    label: InitVar[str] = "good-bin window"

    def __post_init__(self, label) -> None:
        first = _bin_index(self.first, f"{label} first")
        last = _bin_index(self.last, f"{label} last")
        if first > last:
            raise ValueError(f"{label} [{first}, {last}] is reversed.")
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "last", last)

    def validate_length(self, n_bins: int, *, label="good-bin window") -> None:
        if n_bins < 1 or self.last >= n_bins:
            raise ValueError(f"{label} [{self.first}, {self.last}] is outside {n_bins} bins.")

    @property
    def slice(self) -> slice:
        return slice(self.first, self.last + 1)


def good_window(grouping: dict[str, Any] | None, n_bins: int) -> BinWindow:
    """Read a declared window; absent endpoints select the full aligned record."""
    grouping = {} if grouping is None else grouping
    window = BinWindow(grouping.get("first_good_bin", 0), grouping.get("last_good_bin", n_bins - 1))
    window.validate_length(n_bins)
    return window


def validated_count_arrays(*arrays: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    """Validate a public count-array boundary without truncation or broadcasting."""
    values = tuple(np.asarray(array) for array in arrays)
    if any(value.ndim != 1 for value in values):
        raise ValueError("count arrays must have one-dimensional shape.")
    if any(value.shape != values[0].shape for value in values[1:]):
        raise ValueError("count arrays must have equal shape.")
    if any(value.dtype.kind not in "biuf" for value in values):
        raise ValueError("count arrays must contain real numeric values.")
    converted = tuple(np.asarray(value, dtype=np.float64) for value in values)
    if any(not np.all(np.isfinite(value)) for value in converted):
        raise ValueError("count arrays must contain finite values.")
    return converted


def count_timing(
    bin_width_us: float, common_t0_bin: int, t0_time_us: float | None
) -> tuple[float, float]:
    """Validate a uniform acquisition grid, returning its width and exact t0 in μs."""
    if (
        isinstance(bin_width_us, bool)
        or not isinstance(bin_width_us, Real)
        or not np.isfinite(bin_width_us)
        or bin_width_us <= 0
    ):
        raise ValueError("bin width must be finite and positive in μs.")
    common_t0_bin = _bin_index(common_t0_bin, "common t0 bin")
    width = float(bin_width_us)
    if t0_time_us is None:
        return width, (common_t0_bin + 0.5) * width
    if (
        isinstance(t0_time_us, bool)
        or not isinstance(t0_time_us, Real)
        or not np.isfinite(t0_time_us)
    ):
        raise ValueError("t0 time must be finite in μs.")
    return width, float(t0_time_us)


def _count_snapshot(value: NDArray[np.float64]) -> NDArray[np.float64]:
    owned = np.array(value, dtype=np.float64, copy=True, order="C")
    owned.setflags(write=False)
    return owned


@dataclass(frozen=True)
class SharedComponent:
    """One shared parameter's variance, sensitivity and raw-count covariance.

    For corrected counts c = r + g(θ̂ − θ), ``sensitivity`` is g and
    ``count_covariance`` is cov(r, θ̂). Components in a group must describe
    mutually independent parameters; all arrays use its acquisition bins.
    """

    name: str
    variance: float
    sensitivity: NDArray[np.float64]
    count_covariance: NDArray[np.float64]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("shared count components require a name.")
        if (
            isinstance(self.variance, bool)
            or not isinstance(self.variance, Real)
            or not np.isfinite(self.variance)
            or self.variance < 0
        ):
            raise ValueError("shared parameter variance must be finite and non-negative.")
        sensitivity, covariance = validated_count_arrays(self.sensitivity, self.count_covariance)
        object.__setattr__(self, "variance", float(self.variance))
        object.__setattr__(self, "sensitivity", _count_snapshot(sensitivity))
        object.__setattr__(self, "count_covariance", _count_snapshot(covariance))


@dataclass(frozen=True)
class GroupCounts:
    """Grouped counts with independent variance and shared parameter components.

    ``variance=None`` denotes the Poisson count model. Arrays are copied and
    read-only, so changing an input buffer cannot invalidate the checked shape.
    """

    counts: NDArray[np.float64]
    variance: NDArray[np.float64] | None = None
    shared: tuple[SharedComponent, ...] = ()
    noise: CountingNoise | None = None

    @classmethod
    def from_value(cls, value: GroupCounts | ArrayLike) -> GroupCounts:
        """Accept an existing validated group or raw Poisson count arrays."""
        return value if isinstance(value, cls) else cls(value)

    @property
    def independent_variance(self) -> NDArray[np.float64]:
        """Independent count variance before any shared correction components."""
        return self.counts if self.variance is None else self.variance

    def __post_init__(self) -> None:
        arrays = (self.counts,) if self.variance is None else (self.counts, self.variance)
        values = validated_count_arrays(*arrays)
        if self.variance is not None and np.any(values[1] < 0):
            raise ValueError("count variance must be non-negative.")
        shared = tuple(self.shared)
        if self.variance is None and shared:
            raise ValueError("shared corrections require explicit independent count variance.")
        if any(not isinstance(component, SharedComponent) for component in shared):
            raise ValueError("shared count corrections require SharedComponent values.")
        if any(component.sensitivity.shape != values[0].shape for component in shared):
            raise ValueError("shared count components must have the count shape.")
        if len({component.name for component in shared}) != len(shared):
            raise ValueError("shared count components must have distinct names.")
        if shared:
            positive = values[1] > 0
            normalized = []
            for component in shared:
                covariance = component.count_covariance
                if np.any(covariance[~positive] != 0) or (
                    component.variance == 0 and np.any(covariance != 0)
                ):
                    raise ValueError("shared count covariance requires non-zero source variance.")
                if component.variance > 0:
                    normalized.append(
                        covariance[positive]
                        / np.sqrt(values[1][positive])
                        / np.sqrt(component.variance)
                    )
            if normalized:
                influence = np.column_stack(normalized)
                # Normalising by each parameter's σ makes the joint covariance
                # test invariant to the units chosen for counts or parameters.
                residual = np.eye(len(normalized)) - influence.T @ influence
                if not np.all(np.isfinite(residual)) or np.linalg.eigvalsh(residual)[0] < (
                    -64 * np.finfo(float).eps * len(normalized)
                ):
                    raise ValueError(
                        "shared components require a positive-semidefinite joint covariance."
                    )
        for name, value in zip(("counts", "variance"), values):
            object.__setattr__(self, name, _count_snapshot(value))
        object.__setattr__(self, "shared", shared)


def linear_combination_variance(
    group: GroupCounts, edges: ArrayLike, weights: ArrayLike | None = None
) -> NDArray[np.float64]:
    """Variance of each weighted bin sum, including estimation-window overlap.

    For coefficients a, each shared parameter adds (Σag)² var(θ̂) +
    2(Σag)(Σa cov(r, θ̂)) to the independent Poisson term Σa²v. Edges
    select half-open acquisition-bin intervals; weights cover the whole group.
    """
    bounds = np.asarray(edges)
    if (
        bounds.ndim != 1
        or bounds.dtype.kind not in "iu"
        or bounds.size < 2
        or bounds[0] < 0
        or bounds[-1] > group.counts.size
        or np.any(bounds[1:] <= bounds[:-1])
    ):
        raise ValueError("variance edges must be increasing integer bounds within the count shape.")
    coefficients = np.ones(group.counts.size) if weights is None else np.asarray(weights)
    if coefficients.shape != group.counts.shape:
        raise ValueError("variance weights must have the count shape.")
    (coefficients,) = validated_count_arrays(coefficients)
    bounds = np.asarray(bounds, dtype=np.intp)
    window = slice(int(bounds[0]), int(bounds[-1]))
    starts = bounds[:-1] - bounds[0]
    v = group.independent_variance
    if np.any(v < 0):
        raise ValueError(
            "Poisson count variance requires non-negative counts or explicit variance."
        )
    result = np.add.reduceat((coefficients**2 * v)[window], starts)
    magnitude = result.copy()
    for component in group.shared:
        sensitivity = np.add.reduceat((coefficients * component.sensitivity)[window], starts)
        covariance = np.add.reduceat((coefficients * component.count_covariance)[window], starts)
        shared_variance = sensitivity**2 * component.variance
        overlap = 2 * sensitivity * covariance
        result += shared_variance + overlap
        magnitude += shared_variance + np.abs(overlap)
    tolerance = 32 * np.finfo(np.float64).eps * magnitude
    if not np.all(np.isfinite(result)):
        raise ValueError("count linear-combination variance is not finite.")
    if np.any(result < -tolerance):
        raise ValueError("count covariance gives a negative linear-combination variance.")
    return np.maximum(result, 0.0)


@dataclass(frozen=True)
class AlignmentCrop:
    """Observed-bin mapping; offsets and anchor use the cropped local coordinate."""

    common_t0_bin: int
    detector_offsets: tuple[tuple[int, int], ...]
    group_lengths: tuple[int, int]
    length: int
    first_bin: int = 0
    timing_residuals_us: tuple[tuple[int, float], ...] = ()
    timing_sources: tuple[tuple[int, str], ...] = ()
    timing_strategy: str = ""
    acquired_detectors: tuple[tuple[int, int, int], ...] = ()

    @property
    def timing_spread_us(self) -> float:
        """Full residual range in μs; an integer approximation, not uncertainty."""
        values = [value for _, value in self.timing_residuals_us]
        return max(values, default=0.0) - min(values, default=0.0)

    def to_dict(self) -> dict:
        """Export the resolved mapping and derived fractional spread in μs."""
        return {**asdict(self), "timing_spread_us": self.timing_spread_us}

    def window(
        self,
        grouping: dict,
        *,
        offset_bins: int = 0,
        allow_leading_clip: bool = True,
    ) -> BinWindow:
        """Translate explicit bounds to this grid, optionally clipping leading support.

        ``offset_bins`` maps the request's aligned coordinate to the uncropped
        grid. Absent endpoints select observed support without translation.
        When ``allow_leading_clip`` is false, an explicit translated start
        before ``self.first_bin`` raises ``ValueError`` instead of clipping.
        """
        offset_bins = _bin_index(offset_bins, "good-bin window coordinate offset", signed=True)
        first = (
            _bin_index(grouping["first_good_bin"], "good-bin window first") + offset_bins
            if "first_good_bin" in grouping
            else self.first_bin
        )
        if not allow_leading_clip and "first_good_bin" in grouping and first < self.first_bin:
            raise ValueError(
                f"good-bin window start {first} is outside observed support "
                f"[{self.first_bin}, {self.first_bin + self.length - 1}]."
            )
        last = (
            _bin_index(grouping["last_good_bin"], "good-bin window last") + offset_bins
            if "last_good_bin" in grouping
            else self.first_bin + self.length - 1
        )
        window = BinWindow(max(self.first_bin, first) - self.first_bin, last - self.first_bin)
        window.validate_length(self.length)
        return window

    def __post_init__(self) -> None:
        object.__setattr__(self, "common_t0_bin", _bin_index(self.common_t0_bin, "common t0 bin"))
        object.__setattr__(self, "first_bin", _bin_index(self.first_bin, "first observed bin"))
        lengths = tuple(_bin_index(value, "group length") for value in self.group_lengths)
        length = _bin_index(self.length, "aligned length")
        if len(lengths) != 2 or length < 1 or length > min(lengths):
            raise ValueError("alignment crop requires two non-empty groups covering its length.")
        offsets = tuple(
            (
                _bin_index(index, "detector index"),
                _bin_index(offset, "detector offset", signed=True),
            )
            for index, offset in self.detector_offsets
        )
        if len({index for index, _offset in offsets}) != len(offsets):
            raise ValueError("alignment crop must record each detector once.")
        object.__setattr__(
            self, "acquired_detectors", tuple(tuple(v) for v in self.acquired_detectors)
        )
        object.__setattr__(self, "detector_offsets", offsets)
        object.__setattr__(self, "group_lengths", lengths)
        object.__setattr__(self, "length", length)


def crop_to_good_support(alignment: AlignmentCrop, window: BinWindow):
    """Remove unused context while retaining nonnegative local t0 coordinates.

    Raw k maps to local r by the detector offset. Removing L leading bins
    subtracts L from both that offset and t0, preserving elapsed time in µs.
    """
    first = min(window.first, alignment.common_t0_bin)
    length = window.last + 1 - first
    return (
        replace(
            alignment,
            first_bin=alignment.first_bin + first,
            common_t0_bin=alignment.common_t0_bin - first,
            detector_offsets=tuple((i, value - first) for i, value in alignment.detector_offsets),
            group_lengths=tuple(value - first for value in alignment.group_lengths),
            length=length,
        ),
        BinWindow(window.first - first, window.last - first),
    )


@dataclass(frozen=True)
class ForwardBackwardCounts:
    """Aligned forward/backward counts with one validated window and time grid.

    ``alignment`` owns the common t0 bin; ``t0_time_us`` preserves any sub-bin
    residual. Background provenance stores its constant levels; standard errors
    are exported from the shared count components.
    """

    forward: GroupCounts
    backward: GroupCounts
    t0_time_us: float
    bin_width_us: float
    window: BinWindow
    alignment: AlignmentCrop
    corrections: CorrectionOutcomes = CorrectionOutcomes()
    calibration_window: BinWindow | None = None
    effective_recipe: EffectiveReductionRecipe | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.forward, GroupCounts) or not isinstance(self.backward, GroupCounts):
            raise ValueError("forward and backward counts require GroupCounts values.")
        if self.forward.counts.shape != self.backward.counts.shape:
            raise ValueError("forward and backward counts must have equal shape.")
        n = self.forward.counts.size
        if n < 1:
            raise ValueError("forward/backward counts require at least one bin.")
        if (self.forward.variance is None) != (self.backward.variance is None):
            raise ValueError("count variance must be present for both groups or neither.")
        if not isinstance(self.window, BinWindow) or not isinstance(self.alignment, AlignmentCrop):
            raise ValueError("counts require a BinWindow and AlignmentCrop.")
        self.window.validate_length(n)
        if self.calibration_window is not None:
            self.calibration_window.validate_length(n)
        if self.alignment.length != n:
            raise ValueError("alignment crop length must equal the count shape.")
        width, t0 = count_timing(self.bin_width_us, self.common_t0_bin, self.t0_time_us)
        object.__setattr__(self, "bin_width_us", width)
        object.__setattr__(self, "t0_time_us", t0)
        if not isinstance(self.corrections, CorrectionOutcomes):
            raise ValueError("grouped counts require typed correction outcomes")

    @property
    def common_t0_bin(self) -> int:
        return self.alignment.common_t0_bin

    @property
    def background_level(self) -> tuple[float, float] | None:
        effective = self.corrections.background.effective
        if effective is None or "values" not in effective:
            return None
        forward, backward = effective["values"]
        return float(forward), float(backward)


def native_time_window(time, good_window: BinWindow, bounds) -> BinWindow:
    """Select inclusive native observations, using good support for omitted bounds."""
    t_min, t_max = bounds
    if t_min is not None and t_max is not None and t_min > t_max:
        raise ValueError("Integration window requires t_min <= t_max.")
    mask = time_window_mask(time, t_min, t_max)
    if t_min is None:
        mask[: good_window.first] = False
    if t_max is None:
        mask[good_window.last + 1 :] = False
    selected = np.flatnonzero(mask)
    if not selected.size:
        raise ValueError("Integration window contains no bins.")
    return BinWindow(int(selected[0]), int(selected[-1]))


def native_count_time(length, bin_width_us, common_t0_bin, t0_time_us):
    """Stamp native bin centres using the local anchor plus exact-t0 residual."""
    residual = (common_t0_bin + 0.5) * bin_width_us - t0_time_us
    return (np.arange(length, dtype=np.float64) - common_t0_bin) * bin_width_us + residual
