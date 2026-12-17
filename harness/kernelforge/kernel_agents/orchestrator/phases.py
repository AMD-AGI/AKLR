# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Phase and gate definitions for kernel development tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kernel_agents.tracker.schema import Iteration


class PhaseStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    GREEN = "green"       # gate met
    YELLOW = "yellow"     # improved but gate not met
    RED = "red"           # no improvement or regression
    PLATEAUED = "plateaued"
    SKIPPED = "skipped"


@dataclass
class Gate:
    """A measurable criterion for passing a phase."""

    name: str
    metric: str           # "snr_db", "wall_ms", "speedup"
    threshold: float
    comparison: str = "gte"  # "gte" (≥), "lte" (≤)

    def check(self, value: float) -> bool:
        if self.comparison == "gte":
            return value >= self.threshold
        elif self.comparison == "lte":
            return value <= self.threshold
        return False

    def __str__(self):
        op = "≥" if self.comparison == "gte" else "≤"
        return f"{self.name}: {self.metric} {op} {self.threshold}"


@dataclass
class Phase:
    """A development phase with gates and tracking."""

    name: str
    description: str
    gates: list[Gate] = field(default_factory=list)
    status: PhaseStatus = PhaseStatus.PENDING
    fellow: str = ""        # which fellow agent handles this
    backend: str = ""       # flydsl, hip, triton
    iterations: int = 0
    best_wall_ms: float | None = None
    best_snr_db: float | None = None
    notes: str = ""

    def __str__(self):
        gates_str = ", ".join(str(g) for g in self.gates)
        return f"Phase {self.name} [{self.status.value}]: {self.description} | Gates: {gates_str}"


def create_standard_phases(
    target_wall_ms: float | None = None,
    baseline_wall_ms: float | None = None,
    backends: list[str] | None = None,
) -> list[Phase]:
    """Create the standard 4-phase development plan."""
    phases = [
        Phase(
            name="A",
            description="Reference baseline — establish correctness and baseline performance",
            gates=[Gate("correctness", "snr_db", 30.0, "gte")],
        ),
        Phase(
            name="B",
            description="Initial port — get kernel working with correct output",
            gates=[Gate("correctness", "snr_db", 30.0, "gte")],
        ),
    ]

    if target_wall_ms is not None:
        phases.append(Phase(
            name="C",
            description=f"Performance optimization — reach {target_wall_ms} ms target",
            gates=[
                Gate("correctness", "snr_db", 30.0, "gte"),
                Gate("performance", "wall_ms", target_wall_ms, "lte"),
            ],
        ))

    phases.append(Phase(
        name="D",
        description="Module-level optimization — optimize full pipeline",
        gates=[
            Gate("correctness", "snr_db", 30.0, "gte"),
        ] + ([Gate("e2e_perf", "wall_ms", target_wall_ms, "lte")] if target_wall_ms else []),
    ))

    return phases
