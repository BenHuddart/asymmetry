"""Accepted-cycle diagnostics for grouped MaxEnt refinement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MaxEntDiagnostics:
    """Per-cycle convergence diagnostics."""

    cycles: list[int] = field(default_factory=list)
    chi2: list[float] = field(default_factory=list)
    entropy: list[float] = field(default_factory=list)
    test: list[float] = field(default_factory=list)
    sconv: list[float] = field(default_factory=list)
    phases: list[dict[int, float]] = field(default_factory=list)
    amplitudes: list[dict[int, float]] = field(default_factory=list)
    backgrounds: list[dict[int, float]] = field(default_factory=list)

    def append(
        self,
        *,
        cycle: int,
        chi2: float,
        entropy: float,
        test: float,
        sconv: float,
        phases: dict[int, float],
        amplitudes: dict[int, float],
        backgrounds: dict[int, float],
    ) -> None:
        self.cycles.append(int(cycle))
        self.chi2.append(float(chi2))
        self.entropy.append(float(entropy))
        self.test.append(float(test))
        self.sconv.append(float(sconv))
        self.phases.append({int(k): float(v) for k, v in phases.items()})
        self.amplitudes.append({int(k): float(v) for k, v in amplitudes.items()})
        self.backgrounds.append({int(k): float(v) for k, v in backgrounds.items()})

    def to_dict(self) -> dict[str, Any]:
        """Return a compact JSON-serialisable diagnostics payload."""
        return {
            "cycles": list(self.cycles),
            "chi2": list(self.chi2),
            "entropy": list(self.entropy),
            "test": list(self.test),
            "sconv": list(self.sconv),
            "phases": [dict(row) for row in self.phases],
            "amplitudes": [dict(row) for row in self.amplitudes],
            "backgrounds": [dict(row) for row in self.backgrounds],
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> MaxEntDiagnostics:
        """Build diagnostics from a serialised payload."""
        diag = cls()
        if not isinstance(data, dict):
            return diag
        diag.cycles = [int(v) for v in data.get("cycles", [])]
        diag.chi2 = [float(v) for v in data.get("chi2", [])]
        diag.entropy = [float(v) for v in data.get("entropy", [])]
        diag.test = [float(v) for v in data.get("test", [])]
        diag.sconv = [float(v) for v in data.get("sconv", [])]
        diag.phases = [
            {int(k): float(v) for k, v in row.items()}
            for row in data.get("phases", [])
            if isinstance(row, dict)
        ]
        diag.amplitudes = [
            {int(k): float(v) for k, v in row.items()}
            for row in data.get("amplitudes", [])
            if isinstance(row, dict)
        ]
        diag.backgrounds = [
            {int(k): float(v) for k, v in row.items()}
            for row in data.get("backgrounds", [])
            if isinstance(row, dict)
        ]
        return diag
