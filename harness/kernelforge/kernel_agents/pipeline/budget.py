# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Budget and exit control — prevent runaway token consumption.

Three exit mechanisms:

  1. TOKEN BUDGET: Hard cap on total tokens consumed across all agents.
     When exceeded, all agents stop immediately.

  2. TIME BUDGET: Wall-clock time limit for the entire pipeline.
     Includes SLURM wait time.

  3. GOAL CHECK: After each stage, check if the goal is already met.
     If baseline is already at 1.2× target, skip the sweep entirely.

  4. FORCE STOP: External kill file that any agent checks before continuing.
     Touch <workspace>/.stop to halt all agents.

Usage:
    budget = Budget(max_tokens=500_000, max_hours=4.0)
    budget.start()

    # Before every expensive operation:
    budget.check()  # raises BudgetExhausted if over limit

    # Record token usage:
    budget.add_tokens(1500)

    # Force stop from outside:
    touch <workspace>/.stop
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path


class BudgetExhausted(Exception):
    """Raised when any budget limit is exceeded."""


class ForceStop(Exception):
    """Raised when .stop file is detected."""


class GoalMet(Exception):
    """Raised when the optimization target is already met."""


@dataclass
class Budget:
    """Track and enforce resource budgets for the pipeline."""

    # Limits
    max_tokens: int = 500_000         # Total token budget across all agents
    max_hours: float = 8.0            # Wall-clock time limit
    max_retries_total: int = 10       # Max total retries across all jobs

    # Tracking
    tokens_used: int = 0
    start_time: float = 0.0
    retries_total: int = 0

    # Goal
    target_tflops: float = 0.0       # Stop if this is met
    current_best_tflops: float = 0.0

    # Force stop
    workspace: str = ""

    def start(self) -> None:
        """Start the budget clock."""
        self.start_time = time.time()

    def check(self) -> None:
        """Check all budget limits. Raises exception if any exceeded."""
        # 1. Force stop file
        if self.workspace:
            stop_file = Path(self.workspace) / ".stop"
            if stop_file.exists():
                raise ForceStop(
                    f"Force stop detected: {stop_file}\n"
                    f"Remove with: rm {stop_file}"
                )

        # 2. Token budget
        if self.tokens_used >= self.max_tokens:
            raise BudgetExhausted(
                f"Token budget exhausted: {self.tokens_used:,} / {self.max_tokens:,} tokens"
            )

        # 3. Time budget
        if self.start_time > 0:
            elapsed_hours = (time.time() - self.start_time) / 3600
            if elapsed_hours >= self.max_hours:
                raise BudgetExhausted(
                    f"Time budget exhausted: {elapsed_hours:.1f} / {self.max_hours} hours"
                )

        # 4. Retry budget
        if self.retries_total >= self.max_retries_total:
            raise BudgetExhausted(
                f"Retry budget exhausted: {self.retries_total} / {self.max_retries_total} retries"
            )

    def check_goal(self) -> None:
        """Check if the optimization target is already met."""
        if self.target_tflops > 0 and self.current_best_tflops >= self.target_tflops:
            raise GoalMet(
                f"Goal met: {self.current_best_tflops:.1f} >= {self.target_tflops:.1f} TFLOPS"
            )

    def add_tokens(self, count: int) -> None:
        """Record token usage."""
        self.tokens_used += count

    def record_retry(self) -> None:
        """Record a retry attempt."""
        self.retries_total += 1

    @property
    def elapsed_hours(self) -> float:
        if self.start_time == 0:
            return 0.0
        return (time.time() - self.start_time) / 3600

    @property
    def remaining_hours(self) -> float:
        return max(0, self.max_hours - self.elapsed_hours)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.tokens_used)

    def summary(self) -> str:
        return (
            f"Budget: {self.tokens_used:,}/{self.max_tokens:,} tokens | "
            f"{self.elapsed_hours:.1f}/{self.max_hours}h | "
            f"{self.retries_total}/{self.max_retries_total} retries"
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2, default=str))

    @classmethod
    def load(cls, path: Path) -> Budget:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        b = cls()
        for k, v in data.items():
            if hasattr(b, k):
                setattr(b, k, v)
        return b
