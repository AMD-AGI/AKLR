# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Experiment tracker — persistent JSON-file storage for kernel development experiments."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from kernel_agents.tracker.schema import Experiment, Iteration


class ExperimentTracker:
    """Manages experiment lifecycle and persistence.

    Each experiment is stored as a single JSON file in the experiments directory.
    Files are named {experiment_id}.json.
    """

    def __init__(self, experiments_dir: str | Path):
        self.dir = Path(experiments_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._on_complete_callbacks: list[Callable[[Experiment], None]] = []

    def on_complete(self, callback: Callable[[Experiment], None]) -> None:
        """Register a callback to run when an experiment completes."""
        self._on_complete_callbacks.append(callback)

    def mark_complete(self, experiment_id: str) -> Experiment:
        """Mark an experiment as complete and fire callbacks."""
        exp = self._load(experiment_id)
        for cb in self._on_complete_callbacks:
            # Completion hooks are isolated so one optional observer cannot
            # prevent persistence or later hooks from running.
            with suppress(Exception):
                cb(exp)
        return exp

    def _path(self, experiment_id: str) -> Path:
        return self.dir / f"{experiment_id}.json"

    def _save(self, experiment: Experiment) -> None:
        with open(self._path(experiment.experiment_id), "w") as f:
            json.dump(experiment.to_dict(), f, indent=2)

    def _load(self, experiment_id: str) -> Experiment:
        path = self._path(experiment_id)
        if not path.exists():
            raise FileNotFoundError(f"Experiment not found: {experiment_id}")
        with open(path) as f:
            return Experiment.from_dict(json.load(f))

    def create(
        self,
        task_id: str = "",
        backend: str = "",
        fellow: str = "",
        description: str = "",
        target_wall_ms: float | None = None,
        baseline_wall_ms: float | None = None,
        noise_floor_pct: float = 3.0,
    ) -> Experiment:
        """Create a new experiment and persist it."""
        exp = Experiment(
            experiment_id=str(uuid.uuid4())[:8],
            task_id=task_id,
            backend=backend,
            fellow=fellow,
            description=description,
            target_wall_ms=target_wall_ms,
            baseline_wall_ms=baseline_wall_ms,
            noise_floor_pct=noise_floor_pct,
        )
        self._save(exp)
        return exp

    def get(self, experiment_id: str) -> Experiment:
        """Load an experiment by ID."""
        return self._load(experiment_id)

    def log_iteration(self, experiment_id: str, **kwargs) -> Iteration:
        """Add a new iteration to an experiment and persist."""
        exp = self._load(experiment_id)
        iteration = exp.add_iteration(**kwargs)
        self._save(exp)
        return iteration

    def set_llm_usage(self, experiment_id: str, usage: dict) -> None:
        """Persist the run's total LLM token spend onto the experiment.

        ``usage`` is the canonical totals dict from
        :class:`~kernel_agents.tracker.usage.UsageAccumulator`. No-op on an
        empty/falsy usage so a no-agent run leaves the field unset.
        """
        if not usage:
            return
        exp = self._load(experiment_id)
        exp.llm_usage = dict(usage)
        self._save(exp)

    def set_effort(self, experiment_id: str, effort: dict) -> None:
        """Persist the run's effort summary onto the experiment. No-op on empty."""
        if not effort:
            return
        exp = self._load(experiment_id)
        exp.effort = dict(effort)
        self._save(exp)

    def set_baseline(self, experiment_id: str, baseline_wall_ms: float) -> None:
        """Persist an auto-measured baseline onto an experiment.

        No-op if the experiment already has a baseline — task-supplied
        baselines take precedence over the measured anchor.
        """
        exp = self._load(experiment_id)
        if exp.baseline_wall_ms is None:
            exp.baseline_wall_ms = baseline_wall_ms
            self._save(exp)

    def update_iteration(self, experiment_id: str, iteration_id: int, **kwargs) -> None:
        """Patch fields on an already-logged iteration.

        The loop only knows the agent rationale after the kernel has been
        generated, and only knows the final revert reason after the keep/revert
        decision.  Persisting those late facts lets later runs seed their
        do-not-repeat list from real failed attempts.
        """
        exp = self._load(experiment_id)
        for iteration in exp.iterations:
            if iteration.iteration_id == iteration_id:
                for key, value in kwargs.items():
                    if key in iteration.__dataclass_fields__:
                        setattr(iteration, key, value)
                self._save(exp)
                return
        raise IndexError(f"iteration {iteration_id} not found in {experiment_id}")

    def list_experiments(self) -> list[Experiment]:
        """List all experiments, newest first."""
        experiments = []
        for path in sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with open(path) as f:
                    data = json.load(f)
                # The same directory intentionally contains roofline and
                # direct-run artifacts. They are JSON, but not Experiment
                # records and must not abort history loading or self-evolution.
                if not isinstance(data, dict) or not data.get("experiment_id"):
                    continue
                experiments.append(Experiment.from_dict(data))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        return experiments

    def get_best(self, experiment_id: str) -> Iteration | None:
        """Get the best-performing iteration from an experiment."""
        return self._load(experiment_id).best_iteration()

    def summary(self, experiment_id: str) -> str:
        """Get a formatted summary table for an experiment."""
        return self._load(experiment_id).summary_table()
