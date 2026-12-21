# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Autonomous iteration loop — Karpathy autoresearch-style kernel optimization.

Core pattern:
  1. Agent proposes a single-file change to the kernel
  2. Git commit the change (for isolation)
  3. Run 5-stage validation pipeline
  4. If valid: benchmark → log → keep
  5. If invalid or regression: git revert → try again
  6. Repeat until gate met, plateau detected, or budget exhausted

Key properties:
  - Single file modified per iteration (clean diffs)
  - Every iteration is a git commit (auditable history)
  - Fixed time budget per iteration (comparable experiments)
  - Automatic plateau detection (stop when stuck)
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kernel_agents.config import Config
from kernel_agents.loop.explore import (
    ExplorePlan,
    PlanAction,
    hold_directive,
    needs_best_restore,
)
from kernel_agents.loop.gating import (
    TriedFailedLog,
    change_signature,
    diff_fingerprint,
    grounding_gaps,
    pmc_axis_conflict,
)
from kernel_agents.loop.validation import run_validation_pipeline
from kernel_agents.mcp_server.tools.bench import bench_wallclock
from kernel_agents.mcp_server.tools.pmc import profile_pmc
from kernel_agents.mcp_server.tools.registers import check_registers
from kernel_agents.monitor.decision_timeline import DecisionTimeline
from kernel_agents.orchestrator.errors import SDKResultError, backoff_seconds
from kernel_agents.pipeline.bottleneck import attribute
from kernel_agents.pipeline.driver_contract import (
    CorrectnessSpec,
    covering_checks,
    uncovered_files,
)
from kernel_agents.pipeline.effort import format_effort, summarize_effort
from kernel_agents.pipeline.hardware import (
    DEFAULT_CU_COUNT,
    capture_rocminfo,
    parse_rocminfo_cu_count,
    resolve_cu_count,
)
from kernel_agents.pipeline.kernel_roofline import analyze_kernel_task, gap_directive
from kernel_agents.pipeline.lever_policy import (
    detect_lever_families,
    detect_microarch_levers,
    diversify_directive,
)
from kernel_agents.pipeline.perf_sweep import (
    format_points,
    shape_key,
    sweep_regressions,
    sweep_shapes,
)
from kernel_agents.pipeline.roofline import (
    COMPUTE_LEVER,
    MEMORY_LEVER,
    analyze_gemm,
    concurrency_lever,
    roofline_directive,
)
from kernel_agents.pipeline.stop_policy import plateau_reason, should_stop_on_plateau
from kernel_agents.rtk import smart_wrap
from kernel_agents.tracker import Experiment, ExperimentTracker


@dataclass
class IterationConfig:
    """Configuration for the autonomous iteration loop."""

    # Target kernel file (single-file modification)
    kernel_file: str

    # Test driver for validation
    driver_script: str

    # Build command (if needed)
    build_command: list[str] | None = None
    build_dir: str | None = None

    # Shapes for validation pipeline
    shapes: dict = field(default_factory=dict)
    correctness: CorrectnessSpec = field(default_factory=CorrectnessSpec)
    sweep_max_regression_pct: float | None = None
    # Full task contract for the scope-aware engineering roofline analyzer.
    roofline_task: dict = field(default_factory=dict)
    # Optional cheap-oracle shapes for early candidate rejection. When set, the
    # loop first runs correctness + a quick bench on these shapes and only pays
    # for the full production validation/PMC if the candidate clears the early
    # speed bar. This is aimed at short, noisy kernels where most edits are
    # correct-but-not-useful and full PMC is the expensive part.
    cheap_shapes: dict | None = None
    cheap_gate_min_improvement_pct: float = 2.0
    cheap_gate_max_correctness_stage: int = 2

    # Performance targets
    target_wall_ms: float | None = None
    baseline_wall_ms: float | None = None
    snr_threshold: float = 30.0

    # Budget
    max_iterations: int = 100
    max_time_hours: float = 8.0       # overnight budget
    time_per_iteration_sec: int = 300  # 5 min per experiment (Karpathy default)

    # Plateau detection
    plateau_window: int = 3
    plateau_threshold: float = 0.02  # 2% improvement minimum
    # Roofline-aware stop: when the best kernel is still far below its MAF
    # roofline (< ROOFLINE_FRAC), a shallow plateau isn't enough to stop — demand a
    # deeper plateau first so the agent keeps proposing across a deceptive plateau.
    plateau_deep_window: int = 6

    # Valley-crossing. Off by default = greedy never-regress loop. When on, hold up to
    # `explore_budget` valid-but-slower / broken steps against a rollback checkpoint so the
    # agent can land a multi-step rewrite (e.g. split-K) whose first steps are worse.
    explore_mode: bool = False
    explore_budget: int = 3
    # After this many consecutive explore rollbacks with no keep, stop opening new same-basin
    # plans near the optimum and switch lever family instead (0 disables the guard).
    explore_stop_after_rollbacks: int = 2

    # On a transient SDK error (rate-limit / usage / transport), back off and retry the
    # agent call this many times before counting the iteration as failed. Auth errors are not
    # retried (they need human action).
    max_agent_retries: int = 3

    # Noise floor: a new measurement must beat the current best by MORE than this
    # fraction to count as a real improvement. Without it, a measurement that is
    # only noise-level faster (e.g. 0.3% on a kernel with ~3% run-to-run jitter)
    # is falsely KEPT as a NEW BEST.
    noise_floor_pct: float = 2.0
    # For very short kernels (single/double-digit us), one favorable sample can
    # falsely KEEP a regression. When >1, KernelForge remeasures the candidate
    # before updating best and decides on the median of all candidate samples.
    keep_reverify_repeats: int = 1
    keep_reverify_required: bool = False
    # Escalate out of local-tweak plateaus automatically. After this many
    # consecutive small, correctness-passing, non-improving edits, require the
    # next edit to be a structural rewrite. If the agent still returns a small
    # diff, revert it before validation so the loop stops spending runner time
    # on scalar/LDS/address reshuffles that already failed.
    small_change_escalate_after: int = 2
    small_change_max_diff_lines: int = 40
    require_structural_rewrite: bool = False
    reject_repeated_candidates: bool = True

    # Git settings
    git_branch: str = "kernel-agent-optimize"
    workspace_dir: str = "."
    # Store observability outside the git workspace so telemetry is never
    # mistaken for an agent-authored candidate.
    decision_workspace: str | None = None
    backend: str = ""
    fellow: str = ""

    # KB grounding gate (Phase 1). When True, an edit made without consulting the
    # backend pitfalls.md + shared/gpu_arch_gfx950.md is reverted before benching
    # (fail-closed). Default False = advisory-warn only, for safe rollout.
    enforce_grounding: bool = False

    # Warm-start anchor (Phase 2). If the tuning DB has an EXACT known-good config
    # for this (op, backend, shape), surface it. When config_env_var is set, the
    # driver reads its config override from that env var, so the run starts FROM
    # the known-good config and the keep/revert bar is anchored to known-good (the
    # agent must BEAT it, not merely rediscover it). Without the env var the anchor
    # is advisory (no apply hook → don't raise the bar and stall the loop).
    warm_start: bool = True
    config_env_var: str | None = None

    # Ablation toggles (infra/ablation.py): each disables one bottleneck-first
    # mechanism for a leave-one-out arm. use_oracle is reserved (not yet loop-native).
    use_steering: bool = True
    use_attribution: bool = True
    use_prune: bool = True
    use_oracle: bool = True
    pmc_execution_mode: str = "host"
    pmc_counter_set: str = "standard"
    pmc_kernel_filter: str | None = None
    pmc_required: bool = False
    pmc_environment: dict[str, str] = field(default_factory=dict)


@dataclass
class IterationResult:
    """Result of a single iteration."""

    iteration: int
    duration_sec: float
    validation_passed: bool
    validation_summary: str
    wall_ms: float | None = None
    snr_db: float | None = None
    pmc: dict = field(default_factory=dict)
    pmc_diagnosis: str = ""
    vgpr: int | None = None
    kept: bool = False       # True if change was kept, False if reverted
    commit_hash: str = ""
    agent_rationale: str = ""
    revert_reason: str = ""
    candidate_created: bool = True
    admission_passed: bool = True
    admission_status: str = "admitted"
    candidate_fingerprint: str = ""
    changed_lines: int = 0
    cheap_wall_ms: float | None = None
    sweep_ms: dict[str, float] = field(default_factory=dict)
    checks_passed: list[str] = field(default_factory=list)
    tracker_iteration_id: int | None = None


class IterationLoop:
    """Autonomous kernel optimization loop.

    Usage:
        loop = IterationLoop(config, experiment_tracker)
        results = await loop.run(agent_fn)

    Where agent_fn is an async function that:
      1. Reads the current kernel file + experiment history
      2. Proposes a single modification
      3. Returns the rationale for the change
    """

    def __init__(
        self,
        iter_config: IterationConfig,
        tracker: ExperimentTracker,
        config: Config | None = None,
        evolver: Any | None = None,
    ):
        self.ic = iter_config
        self.tracker = tracker
        self.config = config or Config.from_env()
        self.evolver = evolver
        self.experiment: Experiment | None = None
        self.results: list[IterationResult] = []
        decision_workspace = (
            self.ic.decision_workspace
            or getattr(self.config, "experiments_dir", None)
            or getattr(self.tracker, "dir", None)
            or Path(self.ic.workspace_dir).resolve().parent / ".kernelforge"
        )
        self.decisions = DecisionTimeline(decision_workspace)
        # Latest profiler-derived directive (bottleneck axis) fed to the agent so
        # it optimizes the RIGHT thing; seeded from the baseline profile so even
        # iteration 1 is steered.
        self._pmc_hint: str = ""
        # Full merged profiler evidence from the loop-owned rocprofv3 harness.
        # Trio consumes this instead of requiring a non-standard driver
        # ``--profile`` mode (which container harnesses generally do not expose).
        self._pmc_evidence: str = ""
        self._pmc_preflight_failure: str = ""
        # Why the profiler is off for the rest of the campaign: the baseline profile failed, so each candidate's
        # would too, and a hung profiler costs a full PMC timeout every round. Empty while it is on.
        self._pmc_off: str = ""
        # Plateau-diversify state: lever families / microarch levers seen so far
        # across all proposed candidates, plus a one-shot directive injected on a plateau.
        self._tried_families: set[str] = set()
        self._attempted_levers: set[str] = set()
        self._diversify_hint: str = ""
        # CU count for occupancy / roofline concurrency steering — probed from the device at
        # run start (rocminfo), knowledge-base fallback. Not hardcoded: a wrong value misleads
        # the concurrency directive.
        self._cu_count: int = DEFAULT_CU_COUNT
        # Valley-crossing state: the plan machine + the commit to roll back to if a
        # plan is abandoned, and the last kept-best commit (baseline or a KEEP).
        self._explore = ExplorePlan(enabled=self.ic.explore_mode, budget=self.ic.explore_budget,
                                    stop_after_rollbacks=self.ic.explore_stop_after_rollbacks)
        self._plan_checkpoint: str | None = None
        self._last_kept_commit: str | None = None
        self._explore_hint: str = ""   # one-shot "you are mid-rewrite" directive for holds
        self._rf_cache: tuple | None = None   # (best_wall_ms, analyze_gemm dict) memo
        self._measured_roofline: tuple | None = None  # (wall_ms, analyze_measured dict) from bench
        self._kernel_roofline: tuple | None = None  # (best wall_ms, scope-aware ledger)
        self.best_wall_ms: float | None = None
        self.start_time: float = 0
        self.active_wall_s: float | None = None
        self._last_agent_wall_s: float = 0.0
        # Total LLM token spend for the run, populated from the UsageAccumulator
        # passed to run() (empty when no agent / no accumulator). Exposed so an
        # in-process caller can read the run's token cost without reloading the
        # experiment JSON.
        self.llm_usage: dict = {}
        # Why the loop stopped: "gate_met" / "budget_exhausted" / "plateaued"
        # (set on the corresponding break). Exposed so an in-process caller can
        # record the run's termination reason in its own trace.
        self.termination_reason: str = ""
        # Persistent "already tried & reverted" list (Phase 1.3) — surfaced in the
        # prompt so dead ends aren't re-proposed after they scroll out of history.
        self._tried = TriedFailedLog()
        # Gate feedback to prepend to the NEXT iteration's prompt (e.g. "read the
        # pitfalls file first").
        self._gate_feedback: str = ""
        self._small_no_gain_streak: int = 0
        self._require_structural_rewrite: bool = self.ic.require_structural_rewrite
        self._cheap_best_ms: float | None = None
        self._pending_cheap_ms: float | None = None
        self._baseline_digests: dict[str, str] = {}
        self._baseline_sweep_ms: dict[str, float] = {}
        self._baseline_contract_failure: str = ""
        self._sweep_preflight_failure: str = ""
        self._candidate_changed_files: set[str] = set()
        # (env_var, prior_value) saved when the warm-start anchor exports a config
        # override, so run() can restore the process env afterwards (no leak).
        self._env_override: tuple[str, str | None] | None = None

    def _append_result(self, result: IterationResult) -> None:
        """Keep result storage and the observable decision ledger in one place."""
        self.results.append(result)
        if result.admission_status == "baseline":
            decision = "MEASURE"
        elif result.kept:
            decision = "KEEP"
        else:
            decision = "REVERT" if result.candidate_created else "REJECT"
        reason = result.revert_reason or result.validation_summary
        self.decisions.record(
            "iteration",
            actor=self.ic.fellow or "optimization-loop",
            stage="optimize",
            task=Path(self.ic.kernel_file).name,
            decision=decision,
            reason=reason,
            status=result.admission_status,
            evidence={
                "iteration": result.iteration,
                "wall_ms": result.wall_ms,
                "snr_db": result.snr_db,
                "validation_passed": result.validation_passed,
                "changed_lines": result.changed_lines,
                "commit": result.commit_hash,
            },
            content={"agent_rationale": result.agent_rationale},
        )

    def _restore_env(self) -> None:
        """Undo the warm-start config env override so it doesn't leak past this run."""
        if not self._env_override:
            return
        var, prior = self._env_override
        if prior is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = prior
        self._env_override = None

    def _git(self, *args: str) -> str:
        """Run a git command in the workspace."""
        result = subprocess.run(
            ["git", *args],
            cwd=self.ic.workspace_dir,
            capture_output=True, text=True,
            check=False,
        )
        return (result.stdout + "\n" + result.stderr).strip()

    def _git_commit(self, message: str) -> str:
        """Stage ALL changes (tracked edits + NEW files) and commit.

        Uses ``git add -A`` rather than adding only the kernel file: an agent
        commonly lands the winning change in a related tracked file the kernel
        imports (e.g. a ``*_config.py`` defaults module), OR in a brand-new file
        (a new kernel variant it then imports). ``-A`` captures both, so:
          * the keep/revert pattern reverts sibling AND new-file edits (``git
            revert`` deletes files the commit added) — nothing leaks across
            iterations and the kept state matches what was benchmarked, and
          * the cumulative ``base..branch`` diff/patch actually contains the new
            file (``-u`` silently dropped it: benchmarked-but-uncommitted, so the
            emitted patch was incomplete and the stray file corrupted the next
            iteration).
        ``-A`` honours ``.gitignore``, so a serving repo must ignore its build
        artifacts (``*.so``, autotune caches, ``__pycache__``) — the standard
        contract — for them to stay out of the commit.
        """
        self._git("add", "-A")
        self._git("commit", "-m", message)
        return self._git("rev-parse", "HEAD")

    def _workspace_has_changes(self) -> bool:
        return bool(self._git("status", "--porcelain"))

    def _restore_uncommitted_workspace(self) -> None:
        """Restore edits from an agent turn that failed before candidate commit."""
        root = Path(self.ic.workspace_dir).resolve()
        subprocess.run(
            ["git", "restore", "--staged", "--worktree", "."],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for value in untracked.splitlines():
            path = (root / value).resolve()
            if path == root or root not in path.parents:
                continue
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
        if self._workspace_has_changes():
            raise RuntimeError("failed to restore workspace after agent error")

    def _seed_tried_from_experiments(self) -> None:
        """Carry failed levers across short restarts of the same kernel task."""
        if self.experiment is None:
            return
        task_id = Path(self.ic.kernel_file).stem
        seeded = 0
        try:
            for exp in self.tracker.list_experiments():
                if exp.experiment_id == self.experiment.experiment_id:
                    continue
                if exp.task_id != task_id:
                    continue
                for iteration in exp.iterations:
                    rationale = getattr(iteration, "agent_rationale", "") or ""
                    no_candidate = getattr(iteration, "admission_status", "") in {
                        "no_change",
                        "design_rejected",
                    }
                    if not rationale or not (
                        iteration.decision == "REVERT" or no_candidate
                    ):
                        continue
                    reason = iteration.revert_reason or (
                        "previous run proved no implementable candidate"
                        if no_candidate
                        else "previous run reverted this lever"
                    )
                    self._tried.record(
                        change_signature(rationale),
                        reason[:120],
                        getattr(iteration, "candidate_fingerprint", "") or "",
                    )
                    seeded += 1
                    if seeded >= 20:
                        break
                if seeded >= 20:
                    break
        except (OSError, ValueError, TypeError, KeyError):
            return
        if seeded:
            print(f"  [memory] seeded {seeded} do-not-repeat entries from prior experiments")

    def _git_revert_last(self) -> None:
        """Revert the last commit (keep/revert pattern)."""
        self._git("revert", "--no-edit", "HEAD")

    def _git_reset_hard(self, commit: str) -> None:
        """Hard-reset the working tree to ``commit`` (valley-crossing rollback).
        Safe in the isolated per-task workspace: discards the abandoned plan's commits."""
        self._git("reset", "--hard", commit)

    async def _resolve_cu_count(self) -> None:
        """Probe the device CU count via rocminfo (authoritative), knowledge-base fallback.
        Best-effort: leaves the default on any failure. Runs the probe off the event loop."""
        arch = getattr(self.config, "gpu_target", None) or os.getenv("GPU_TARGET")
        text = await asyncio.to_thread(capture_rocminfo)
        self._cu_count = resolve_cu_count(arch, rocminfo_text=text)
        src = "probed" if (text and parse_rocminfo_cu_count(text, arch)) else "knowledge-base"
        print(f"  [hw] CU count = {self._cu_count} ({src}, arch={arch or 'unknown'})")

    async def _agent_with_backoff(self, agent_fn, history: str) -> str:
        """Call the agent, retrying transient SDK errors (rate-limit/usage/transport) with
        exponential backoff. Surfaces the real classified cause; does NOT retry auth
        errors or non-SDK exceptions — those re-raise immediately for the caller to record."""
        attempt = 0
        while True:
            try:
                return await agent_fn(self.ic.kernel_file, history)
            except SDKResultError as e:
                if not e.retryable or attempt >= self.ic.max_agent_retries:
                    raise
                delay = backoff_seconds(attempt)
                print(f"  [agent] transient {e} — backoff {delay:.0f}s "
                      f"(retry {attempt + 1}/{self.ic.max_agent_retries})")
                await asyncio.sleep(delay)
                attempt += 1

    async def _agent_for_iteration(self, agent_fn, history: str) -> str:
        """Apply the loop deadline to every provider's complete agent turn."""
        call = self._agent_with_backoff(agent_fn, history)
        timeout = max(
            1.0,
            min(float(self._time_remaining()), float(self.ic.time_per_iteration_sec)),
        )
        started = time.monotonic()
        try:
            return await asyncio.wait_for(call, timeout=timeout)
        finally:
            self._last_agent_wall_s = time.monotonic() - started

    def _enter_hold(self, result: IterationResult, elapsed: float, why: str) -> None:
        """Explore HOLD bookkeeping shared by the invalid and valid-but-slower branches: set
        the one-shot mid-rewrite directive and log the held step."""
        self._explore_hint = hold_directive(self._explore.steps_used, self.ic.explore_budget,
                                            result.wall_ms, self.best_wall_ms)
        print(f"  [HOLD-EXPLORE] {why} ({self._explore.steps_used}/{self.ic.explore_budget}, "
              f"{elapsed:.0f}s)")

    def _set_diversify_hint(self) -> None:
        """Queue a one-shot basin-switch directive steering to an untried lever family."""
        last_family = next(iter(self._tried_families), None)
        self._diversify_hint = diversify_directive(
            last_family, self._tried_families, self._attempted_levers)

    def _handle_nonimproving(self, action: PlanAction, commit_hash: str) -> str:
        """Execute the valley-crossing verdict for an invalid / valid-but-slower candidate.

        Returns a short tag ("REVERT" / "HOLD" / "ROLLBACK") for logging. HOLD leaves the
        candidate's commit in place (so the next iteration builds on it) and records the
        rollback checkpoint on the step that opened the plan; ROLLBACK hard-resets the tree
        to that checkpoint, guaranteeing the shipped result never regresses below the last
        kept best.
        """
        if action is PlanAction.HOLD:
            if self._explore.just_started:
                # Roll back to the last kept-best (or baseline) if this plan is abandoned.
                self._plan_checkpoint = self._last_kept_commit
            return "HOLD"
        if action is PlanAction.ROLLBACK:
            if self._plan_checkpoint:
                self._git_reset_hard(self._plan_checkpoint)
            elif commit_hash:
                self._git_revert_last()   # no checkpoint recorded — undo at least this step
            self._plan_checkpoint = None
            return "ROLLBACK"
        # REVERT (greedy default)
        if commit_hash:
            self._git_revert_last()
        return "REVERT"

    def _record_skill_outcome(self, rationale: str, backend: str, success: bool) -> None:
        """Best-effort: credit/penalize the skills a reverted change used (Phase 5.1)."""
        if self.evolver is None or not (rationale and backend):
            return
        try:
            self.evolver.record_skill_outcome(rationale, backend, success=success)
        except Exception as exc:  # noqa: BLE001 - optional learning boundary
            print(f"  [learning] skill outcome skipped ({type(exc).__name__})")

    def _ensure_tracked(self, result: IterationResult) -> None:
        """Persist proposal/admission failures that never reach the normal bench log."""
        if self.experiment is None or result.tracker_iteration_id is not None:
            return
        try:
            tracked = self.tracker.log_iteration(
                self.experiment.experiment_id,
                config={
                    "iteration": result.iteration,
                    "candidate_created": result.candidate_created,
                },
                snr_db=result.snr_db,
                wall_ms=result.wall_ms,
                cheap_wall_ms=result.cheap_wall_ms,
                pmc=result.pmc,
                pmc_diagnosis=result.pmc_diagnosis,
                vgpr=result.vgpr,
                decision=(
                    "KEEP"
                    if result.kept
                    else "REVERT" if result.candidate_created else ""
                ),
                revert_reason=result.revert_reason,
                agent_rationale=result.agent_rationale,
                candidate_fingerprint=result.candidate_fingerprint,
                changed_lines=result.changed_lines,
                admission_status=result.admission_status,
                sweep_ms=result.sweep_ms,
                checks_passed=result.checks_passed,
            )
            result.tracker_iteration_id = tracked.iteration_id
        except Exception as exc:  # noqa: BLE001 - preserve the primary loop result
            print(f"  [tracker] iteration persistence failed ({type(exc).__name__})")

    def _update_small_change_plateau(self, diff_text: str) -> None:
        """Escalate after repeated small, valid-but-not-faster edits."""
        if self.ic.small_change_escalate_after <= 0:
            return
        if not _is_small_change_diff(diff_text, self.ic.small_change_max_diff_lines):
            self._small_no_gain_streak = 0
            return
        self._small_no_gain_streak += 1
        print(
            f"  [plateau] small non-improving edit "
            f"{self._small_no_gain_streak}/{self.ic.small_change_escalate_after}"
        )
        if self._small_no_gain_streak >= self.ic.small_change_escalate_after:
            self._require_structural_rewrite = True
            self._gate_feedback = _structural_escalation_directive(
                self.ic.small_change_max_diff_lines
            )
            print("  [ESCALATE] local tweaks exhausted — next edit must be structural")

    def _time_remaining(self) -> float:
        """Seconds remaining in the budget."""
        elapsed = time.time() - self.start_time
        return max(0, self.ic.max_time_hours * 3600 - elapsed)

    def _is_budget_exhausted(self) -> bool:
        """Check if time or iteration budget is exhausted."""
        if len(self.results) >= self.ic.max_iterations:
            return True
        # Baseline/profile setup can consume time before the first candidate.
        # Do not require a full per-iteration slice to remain before iteration 1,
        # or a one-iteration run exits immediately after a successful baseline.
        if not self.results:
            return self._time_remaining() <= 0
        return self._time_remaining() < self.ic.time_per_iteration_sec

    def _is_plateaued(self) -> bool:
        """Check if recent iterations show <threshold improvement."""
        kept = [r for r in self.results if r.kept and r.wall_ms is not None]
        if len(kept) < self.ic.plateau_window:
            return False
        recent = [r.wall_ms for r in kept[-self.ic.plateau_window:]]
        if min(recent) == 0:
            return False
        return (max(recent) - min(recent)) / min(recent) < self.ic.plateau_threshold

    def _plateau_streak(self) -> int:
        """Consecutive most-recent kept iterations that are within plateau_threshold of
        the running best (i.e. rounds since the last meaningful improvement)."""
        kept = [r for r in self.results if r.kept and r.wall_ms is not None and r.wall_ms > 0]
        if not kept:
            return 0
        best = min(r.wall_ms for r in kept)
        streak = 0
        for r in reversed(kept):
            if (r.wall_ms - best) / best <= self.ic.plateau_threshold:
                streak += 1
            else:
                break
        return streak

    def _roofline_analysis(self) -> dict | None:
        """Full ``analyze_gemm`` verdict for the current best (bound, achieved BW/FLOP,
        roofline_frac, recommendation), or None if it can't be computed. fp8 GEMM. Memoized on
        best_wall_ms — the plateau check and the directive both call this each iteration, and it
        changes only on a KEEP."""
        # Prefer a MEASURED roofline (analyze_measured from driver-reported flops+hbm_bytes)
        # for the current best — this is general (any op) where analyze_gemm needs M/N/K.
        mr = self._measured_roofline
        if mr is not None and mr[0] == self.best_wall_ms and mr[1] is not None:
            return mr[1]
        p = self.ic.shapes.get("primary", {})
        M, N, K = p.get("M"), p.get("N"), p.get("K")
        if self.best_wall_ms is None or not all(isinstance(x, int) and x > 0 for x in (M, N, K)):
            return None
        if self._rf_cache is not None and self._rf_cache[0] == self.best_wall_ms:
            return self._rf_cache[1]
        try:
            analysis = analyze_gemm(M, N, K, self.best_wall_ms * 1000.0)
        except (TypeError, ValueError):
            return None
        self._rf_cache = (self.best_wall_ms, analysis)
        return analysis

    def _roofline_frac(self) -> float | None:
        """Achieved fraction of the MAF roofline for the current best, or None."""
        if self._kernel_roofline is not None and self._kernel_roofline[0] == self.best_wall_ms:
            efficiency = self._kernel_roofline[1].get("efficiency")
            if isinstance(efficiency, (int, float)) and efficiency > 0:
                return float(efficiency)
        a = self._roofline_analysis()
        return a["roofline_frac"] if a else None

    def _assess_kernel_roofline(
        self,
        wall_ms: float | None,
        pmc_kernel: dict | None = None,
    ) -> dict | None:
        """Assess one host measurement without allowing stale task timing to win."""
        if not self.ic.roofline_task or not isinstance(wall_ms, (int, float)) or wall_ms <= 0:
            return None
        try:
            pmc = {"analysis_kernels": [pmc_kernel]} if pmc_kernel else None
            return analyze_kernel_task(
                self.ic.roofline_task,
                gpu_target=self.config.gpu_target,
                pmc=pmc,
                measured_us=wall_ms * 1000.0,
            )
        except (TypeError, ValueError):
            return None

    def _persist_kernel_roofline(self, assessment: dict) -> None:
        """Persist the latest accepted/baseline ledger next to the experiment."""
        if self.experiment is None:
            return
        try:
            path = self.tracker.dir / f"{self.experiment.experiment_id}.roofline.json"
            path.write_text(json.dumps(assessment, indent=2) + "\n")
        except OSError:
            pass

    def _is_gate_met(self) -> bool:
        """Check if performance target is met."""
        if self.ic.target_wall_ms is None or self.best_wall_ms is None:
            return False
        return self.best_wall_ms <= self.ic.target_wall_ms

    def _exact_warm_start_config(self) -> dict | None:
        """The tuning DB's EXACT known-good entry for this (op, backend, shape).

        Exact-only (not similar-shape) so the anchor bar is trustworthy. Returns
        the golden record {config, wall_ms, ...} or None.
        """
        if self.evolver is None:
            return None
        try:
            from kernel_agents.loop.gating import golden_lookup
            op = Path(self.ic.kernel_file).stem
            backend = self.experiment.backend if self.experiment else ""
            shape = self.ic.shapes.get("primary", {}) or {}
            return golden_lookup(self.evolver.tuning_db._load_golden(), op, backend,
                                 shape, gpu_target=self.config.gpu_target)
        except Exception:  # noqa: BLE001 - optional tuning database boundary
            return None

    async def _warm_start_anchor(self, pristine_ms: float | None) -> float | None:
        """Phase 2: start the run from the known-good config when possible.

        Returns the wall_ms to anchor the keep/revert bar to. When config_env_var
        is set, exports the known-good config into the env (so the driver/kernel
        build inherits it for the whole run) and re-benches — the agent then edits
        on top of known-good and must beat it. Otherwise advisory (returns pristine).
        """
        if not self.ic.warm_start:
            return pristine_ms
        best = self._exact_warm_start_config()
        if not best or not best.get("config"):
            return pristine_ms
        cfg, known_ms = best["config"], best.get("wall_ms")
        print(f"Warm start: exact known-good config {cfg}"
              + (f" → {known_ms:.3f} ms" if isinstance(known_ms, (int, float)) else ""))
        if not self.ic.config_env_var:
            print("  (advisory — set IterationConfig.config_env_var so the driver can "
                  "start from this config and anchor the bar to it)")
            return pristine_ms
        # Apply via env for the whole run, then bench the known-good starting point.
        # Save the prior value so run() can restore it — otherwise the override
        # leaks into the next in-process run (e.g. the next A/B cell).
        import json as _json
        var = self.ic.config_env_var
        self._env_override = (var, os.environ.get(var))
        os.environ[var] = _json.dumps(cfg)
        anchored = await self._measure_baseline()
        if anchored is not None:
            print(f"  Anchored to known-good: {anchored:.3f} ms — agent must beat this")
            return anchored
        print("  known-good config failed to build/bench — keeping pristine baseline")
        return pristine_ms

    async def _measure_baseline(self) -> float | None:
        """Bench the pristine kernel before any agent edit — the speedup anchor.

        Runs the build (if configured) and a wall-clock bench on the primary
        shape. Returns median wall_ms, or None if the unmodified kernel won't
        build/bench (the loop then proceeds without a measured anchor).
        """
        if self.ic.build_command:
            proc = await asyncio.create_subprocess_exec(
                *smart_wrap(list(self.ic.build_command)),
                cwd=self.ic.build_dir or self.ic.workspace_dir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.ic.time_per_iteration_sec // 2,
            )
            if proc.returncode != 0:
                print(f"  Baseline build FAILED: {stderr.decode()[-300:]}")
                return None
        bench_result = await bench_wallclock(
            driver_script=self.ic.driver_script,
            driver_args=["--shape", _shape_str(self.ic.shapes.get("primary", {}))],
        )
        wall_ms = bench_result.get("median_ms")
        assessment = self._assess_kernel_roofline(wall_ms)
        if assessment is not None:
            self._kernel_roofline = (wall_ms, assessment)
            self._persist_kernel_roofline(assessment)
            print(f"  [roofline] {gap_directive(assessment)}")
        return wall_ms

    async def _measure_cheap_baseline(self) -> float | None:
        """Measure the cheap oracle in its own timing domain.

        A cheap shape cannot be compared with ``best_wall_ms`` from the primary
        shape. The old comparison could reject a winner solely because, for
        example, seq=1 and seq=24 have different absolute latency. Keep a
        separate accepted-best anchor for the cheap shape instead.
        """
        if not self.ic.cheap_shapes:
            return None
        cheap_primary = self.ic.cheap_shapes.get(
            "primary", self.ic.cheap_shapes.get("minimal", {})
        )
        if not cheap_primary:
            return None
        if cheap_primary == self.ic.shapes.get("primary", {}) and self.best_wall_ms:
            return self.best_wall_ms
        result = await bench_wallclock(
            driver_script=self.ic.driver_script,
            driver_args=["--shape", _shape_str(cheap_primary)],
        )
        value = result.get("median_ms")
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
        return None

    async def _validate_baseline_contract(self) -> None:
        """Validate the pristine driver contract and capture bit-exact anchors."""
        if not self.ic.correctness.active:
            return
        if self.ic.correctness.coverage:
            try:
                kernel_path = Path(self.ic.kernel_file).resolve().relative_to(
                    Path(self.ic.workspace_dir).resolve()
                )
            except ValueError:
                kernel_path = Path(self.ic.kernel_file)
            gaps = uncovered_files(self.ic.correctness, {str(kernel_path)})
            if gaps:
                self._baseline_contract_failure = (
                    "correctness.coverage does not map editable kernel: "
                    + ", ".join(gaps)
                )
                return
        try:
            report = await run_validation_pipeline(
                driver_script=self.ic.driver_script,
                shapes=self.ic.shapes,
                snr_threshold=self.ic.snr_threshold,
                timeout_per_stage=max(10, self.ic.time_per_iteration_sec // 5),
                run_speed_stage=False,
                correctness=self.ic.correctness,
                baseline_capture=True,
            )
        except Exception as exc:  # noqa: BLE001 - preflight must fail closed
            self._baseline_contract_failure = (
                f"baseline validation raised {type(exc).__name__}: {exc}"
            )
            return
        if not report.correctness_passed:
            self._baseline_contract_failure = report.summary()
            return
        self._baseline_digests = dict(report.digests)
        if self.ic.correctness.regression == "bitexact" and not self._baseline_digests:
            self._baseline_contract_failure = (
                "correctness.regression=bitexact requires baseline output digests"
            )

    async def _measure_sweep(self) -> dict[str, float | None]:
        """Measure every non-primary perf-sweep shape in its own timing domain."""
        measured: dict[str, float | None] = {}
        for shape in sweep_shapes(self.ic.shapes):
            key = shape_key(shape)
            try:
                result = await bench_wallclock(
                    driver_script=self.ic.driver_script,
                    driver_args=["--shape", key],
                )
                value = result.get("median_ms")
            except Exception:  # noqa: BLE001 - a missing timing rejects KEEP
                value = None
            measured[key] = (
                float(value)
                if isinstance(value, (int, float)) and value > 0
                else None
            )
        return measured

    async def run_one_iteration(self, iteration: int) -> IterationResult:
        """Execute a single build→validate→bench→decide iteration."""
        iter_start = time.time()

        coverage_gaps = uncovered_files(
            self.ic.correctness, self._candidate_changed_files
        )
        if coverage_gaps:
            return IterationResult(
                iteration=iteration,
                duration_sec=time.time() - iter_start,
                validation_passed=False,
                validation_summary=(
                    "correctness coverage missing for changed files: "
                    + ", ".join(coverage_gaps)
                ),
                kept=False,
            )

        # Step 1: Build (if configured) — RTK-wrap so a build failure's tail
        # chars are signal, not boilerplate (ninja/cmake collapse 80%+).
        if self.ic.build_command:
            proc = await asyncio.create_subprocess_exec(
                *smart_wrap(list(self.ic.build_command)),
                cwd=self.ic.build_dir or self.ic.workspace_dir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.ic.time_per_iteration_sec // 2,
            )
            if proc.returncode != 0:
                return IterationResult(
                    iteration=iteration,
                    duration_sec=time.time() - iter_start,
                    validation_passed=False,
                    validation_summary=f"BUILD FAILED: {stderr.decode()[-500:]}",
                    kept=False,
                )

        cheap_result = await self._run_cheap_oracle_gate(iteration, iter_start)
        if cheap_result is not None:
            return cheap_result

        # Step 2: 5-stage validation pipeline
        print("  [validate] Running 5-stage validation...")
        report = await run_validation_pipeline(
            driver_script=self.ic.driver_script,
            shapes=self.ic.shapes,
            snr_threshold=self.ic.snr_threshold,
            timeout_per_stage=self.ic.time_per_iteration_sec // 5,
            correctness=self.ic.correctness,
            baseline_digests=(
                self._baseline_digests
                if self.ic.correctness.regression == "bitexact"
                else None
            ),
        )
        for r in report.results:
            status = "PASS" if r.passed else "FAIL"
            snr_str = f" SNR={r.snr_db:.1f}dB" if r.snr_db is not None else ""
            print(f"  [validate] Stage {r.stage} {r.stage_name}: {status}{snr_str}")

        # Correctness stages (1-5) gate the bench; stage 6 (speed vs incumbent)
        # does NOT. Per KernelForge's documented loop
        # (SNR gate -> BENCH -> PMC -> ANALYZE -> DECIDE), every correctness-passing
        # candidate is benched, PMC-profiled and analyzed BEFORE the keep/revert
        # decision, so the agent gets fresh per-iteration bottleneck steering even
        # when a candidate is correct-but-slower (it still reverts at Step 6, but
        # only after refreshing the PMC directive). Placing the stage-6 speed gate AHEAD
        # of bench+PMC would short-circuit profiling for every non-winning candidate and
        # leave the agent to hill-climb on the static baseline verdict — a deviation from
        # the documented profile->analyze->decide loop.
        # Gate the bench on CORRECTNESS stages only; DECISION stages (e.g. Stage 6 "Speed
        # vs incumbent") must NOT block bench/PMC (see ValidationReport.correctness_passed).
        correctness_passed = report.correctness_passed
        if not correctness_passed:
            print(f"  [validate] FAILED at stage {report.failed_stage} (correctness) — skipping bench")
            return IterationResult(
                iteration=iteration,
                duration_sec=time.time() - iter_start,
                validation_passed=False,
                validation_summary=report.summary(),
                kept=False,
            )

        missing_checks: list[str] = []
        for path in sorted(self._candidate_changed_files):
            missing = sorted(
                set(covering_checks(self.ic.correctness, path))
                - report.passed_checks
            )
            if missing:
                missing_checks.append(f"{path}: {', '.join(missing)}")
        if missing_checks:
            return IterationResult(
                iteration=iteration,
                duration_sec=time.time() - iter_start,
                validation_passed=False,
                validation_summary=(
                    "changed files lack passing covering checks: "
                    + "; ".join(missing_checks)
                ),
                kept=False,
                checks_passed=sorted(report.passed_checks),
            )
        if not report.all_passed:
            print(f"  [validate] correct but stage {report.failed_stage} (speed) not yet beaten — "
                  f"benching + profiling anyway, then deciding (documented BENCH->PMC->DECIDE)")

        # Step 3: Benchmark (runs for every correctness-passing candidate)
        print("  [bench] Running benchmark on primary shape...")
        bench_result = await bench_wallclock(
            driver_script=self.ic.driver_script,
            driver_args=["--shape", _shape_str(self.ic.shapes.get("primary", {}))],
        )

        wall_ms = bench_result.get("median_ms")
        candidate_roofline = self._assess_kernel_roofline(wall_ms)
        correctness_snrs = [
            result.snr_db
            for result in report.results
            if result.kind == "correctness" and result.snr_db is not None
        ]
        snr_db = min(correctness_snrs) if correctness_snrs else None
        print(f"  [bench] median={wall_ms} ms  ({bench_result.get('message', '')})")

        # Roofline from MEASURED flops+hbm_bytes (when the driver reports them). This
        # feeds the SAME _roofline_analysis() seam the existing GEMM path uses, so the
        # roofline directive (below) + the roofline-aware plateau stop now also work for
        # NON-GEMM ops (attention/MoE/prefill) where analyze_gemm(M,N,K) can't apply —
        # no separate/duplicate hint. Keyed on wall_ms so it's used only for the kept best.
        if bench_result.get("roofline"):
            self._measured_roofline = (wall_ms, bench_result["roofline"])
            print(f"  [roofline] {bench_result.get('roofline_directive', '')}")

        # Step 4: PMC profiling (host-owned or delegated to the workload harness)
        pmc_diagnosis = ""
        pmc_failure = ""
        pmc_summary: dict = {}
        pmc_kernel: dict | None = None
        try:
            pmc_result = (
                {"success": False, "message": f"profiler off for this campaign ({self._pmc_off})"}
                if self._pmc_off
                else await profile_pmc(
                    driver_script=self.ic.driver_script,
                    driver_args=["--shape", _shape_str(self.ic.shapes.get("primary", {}))],
                    cu_count=self._cu_count,
                    execution_mode=self.ic.pmc_execution_mode,
                    counter_set=self.ic.pmc_counter_set,
                    kernel_filter=self.ic.pmc_kernel_filter,
                    environment=self.ic.pmc_environment,
                )
            )
            pmc_kernels = (
                pmc_result.get("analysis_kernels")
                or pmc_result.get("kernels")
                or []
            )
            if pmc_result.get("success") and pmc_kernels:
                # profile_pmc already bounds this to compact hot-kernel rows.
                # Persist it even when the later performance decision reverts
                # the candidate: a failed optimization can still provide the
                # bottleneck evidence that selects the next lever.
                pmc_summary = pmc_result
                pmc_kernel = pmc_kernels[0]
                candidate_roofline = self._assess_kernel_roofline(wall_ms, pmc_kernel)
                self._pmc_evidence = _pmc_prompt_evidence_set(pmc_kernels)
                pmc_diagnosis = pmc_kernel.get("diagnosis", "")
                print(f"  [pmc] {pmc_diagnosis}")
                # Refresh the directive so the NEXT agent call optimizes the
                # current bottleneck axis instead of guessing.
                hint = _bottleneck_directive(pmc_diagnosis)
                if hint:
                    self._pmc_hint = hint
            else:
                pmc_failure = str(
                    pmc_result.get("message") or "no target-kernel counters"
                )
                print(f"  [pmc] candidate unavailable: {pmc_failure}")
        except Exception as exc:  # noqa: BLE001 - optional profiler boundary
            pmc_failure = f"{type(exc).__name__}: {exc}"
            print(f"  [pmc] candidate unavailable: {pmc_failure}")

        if self.ic.pmc_required and pmc_kernel is None:
            return IterationResult(
                iteration=iteration,
                duration_sec=time.time() - iter_start,
                validation_passed=False,
                validation_summary=(
                    "required candidate PMC did not capture the target kernel: "
                    + (pmc_failure or "no target-kernel counters")
                ),
                wall_ms=wall_ms,
                snr_db=snr_db,
                pmc=pmc_summary,
                kept=False,
                cheap_wall_ms=self._pending_cheap_ms,
            )

        # Step 5: Register check (optional — requires build artifacts)
        vgpr = None
        try:
            reg_result = await check_registers(build_dir=self.ic.build_dir)
            vgpr = reg_result.get("vgpr") if reg_result.get("success") else None
            if vgpr:
                print(f"  [registers] VGPR={vgpr}")
        except Exception as exc:  # noqa: BLE001 - optional register-tool boundary
            print(f"  [registers] skipped ({type(exc).__name__})")

        # Sharper structured directive: decompose the compute-bound case (VGPR-ceiling /
        # memory-latency / ambiguous-needs-oracle) that the string diagnosis lumps
        # together — now that vgpr is known. Supersedes the coarse keyword directive.
        if pmc_kernel is not None and self.ic.use_attribution:
            structured = _structured_hint(
                pmc_kernel, vgpr, self._roofline_frac(), self._cu_count,
                getattr(self.ic, "gpu_target", "gfx950"),
            )
            if structured:
                self._pmc_hint = structured
                print(f"  [bottleneck] {structured}")

        # Baseline fallback to first iteration: if the pristine baseline bench
        # failed (baseline_wall_ms is None), anchor it to the first iteration
        # that produces a wall time. Without this, speedup/micro_speedup stay
        # None forever even when iterations do measure (RCA root cause 3).
        if self.ic.baseline_wall_ms is None and wall_ms is not None:
            self.ic.baseline_wall_ms = wall_ms
            if self.experiment is not None:
                self.experiment.baseline_wall_ms = wall_ms
                try:
                    self.tracker.set_baseline(self.experiment.experiment_id, wall_ms)
                except Exception as exc:  # noqa: BLE001 - tracker must not stop validation
                    print(f"  [tracker] baseline persistence failed ({type(exc).__name__})")
            print(f"  [baseline] anchored to first iteration: {wall_ms:.3f} ms")

        # Step 6: Keep or revert. Require beating the best by MORE than the noise
        # floor, so a noise-level "improvement" is not falsely kept as NEW BEST.
        improved = _beats_best(wall_ms, self.best_wall_ms, self.ic.noise_floor_pct)
        if improved and self.best_wall_ms is not None and self.ic.keep_reverify_repeats > 1:
            samples = [wall_ms] if wall_ms is not None else []
            for index in range(self.ic.keep_reverify_repeats - 1):
                try:
                    extra = await bench_wallclock(
                        driver_script=self.ic.driver_script,
                        driver_args=["--shape", _shape_str(self.ic.shapes.get("primary", {}))],
                    )
                    extra_ms = extra.get("median_ms")
                    if isinstance(extra_ms, (int, float)) and extra_ms > 0:
                        samples.append(float(extra_ms))
                        print(f"  [reverify-candidate] sample {index + 2}/"
                              f"{self.ic.keep_reverify_repeats}: {extra_ms} ms")
                    else:
                        print(f"  [reverify-candidate] sample {index + 2}/"
                              f"{self.ic.keep_reverify_repeats}: invalid")
                except Exception as exc:  # noqa: BLE001 - a strict reverify failure rejects KEEP
                    print(f"  [reverify-candidate] sample {index + 2}/"
                          f"{self.ic.keep_reverify_repeats}: skipped ({type(exc).__name__})")

            wall_ms, improved = _candidate_reverify_decision(
                samples,
                self.best_wall_ms,
                self.ic.noise_floor_pct,
                required_repeats=(
                    self.ic.keep_reverify_repeats
                    if self.ic.keep_reverify_required
                    else 1
                ),
            )
            best_str = f"{self.best_wall_ms:.4f}" if self.best_wall_ms is not None else "n/a"
            wall_str = f"{wall_ms:.4f}" if wall_ms is not None else "n/a"
            verdict = "confirmed" if improved else "not confirmed"
            print(f"  [reverify-candidate] median={wall_str} ms vs best={best_str} ms — {verdict}")
        sweep_ms: dict[str, float] = {}
        sweep_failure = ""
        if improved and self._baseline_sweep_ms:
            candidate_sweep = await self._measure_sweep()
            sweep_ms = {
                shape: value for shape, value in candidate_sweep.items() if value is not None
            }
            limit = (
                self.ic.sweep_max_regression_pct
                if self.ic.sweep_max_regression_pct is not None
                else self.ic.noise_floor_pct
            )
            regressions = sweep_regressions(
                self._baseline_sweep_ms,
                candidate_sweep,
                max_regression_pct=limit,
            )
            if regressions:
                improved = False
                sweep_failure = "shape sweep regression: " + format_points(regressions)
                self._gate_feedback = sweep_failure
                print(f"  [perf-sweep] REJECT — {sweep_failure}")
            else:
                print(f"  [perf-sweep] PASS — {len(candidate_sweep)} shapes")
        if improved:
            self.best_wall_ms = wall_ms
            if candidate_roofline is not None:
                refreshed = self._assess_kernel_roofline(wall_ms, pmc_kernel)
                if refreshed is not None:
                    self._kernel_roofline = (wall_ms, refreshed)
                    self._persist_kernel_roofline(refreshed)

        duration = time.time() - iter_start

        result = IterationResult(
            iteration=iteration,
            duration_sec=duration,
            validation_passed=True,
            validation_summary=(
                report.summary()
                + (f"\n  Perf sweep: FAIL — {sweep_failure}" if sweep_failure else "")
            ),
            wall_ms=wall_ms,
            snr_db=snr_db,
            pmc=pmc_summary,
            pmc_diagnosis=pmc_diagnosis,
            vgpr=vgpr,
            kept=improved,
            cheap_wall_ms=self._pending_cheap_ms,
            sweep_ms=sweep_ms,
            checks_passed=sorted(report.passed_checks),
        )

        # Log to experiment tracker
        if self.experiment:
            tracked = self.tracker.log_iteration(
                self.experiment.experiment_id,
                config={"iteration": iteration, "kept": improved},
                snr_db=snr_db,
                wall_ms=wall_ms,
                cheap_wall_ms=self._pending_cheap_ms,
                pmc=pmc_summary,
                pmc_diagnosis=pmc_diagnosis,
                vgpr=vgpr,
                decision="KEEP" if improved else "REVERT",
                sweep_ms=sweep_ms,
                checks_passed=sorted(report.passed_checks),
            )
            result.tracker_iteration_id = tracked.iteration_id

        # Auto-evolve: log benchmark to tuning DB
        if wall_ms is not None and self.evolver is not None:
            try:
                self.evolver.on_benchmark(
                    operation=Path(self.ic.kernel_file).stem,
                    backend=self.experiment.backend if self.experiment else "unknown",
                    shape=self.ic.shapes.get("primary", {}),
                    config={"iteration": iteration, "kept": improved},
                    wall_ms=wall_ms,
                    snr_db=snr_db,
                    passed_correctness=report.correctness_passed,
                    pmc_diagnosis=pmc_diagnosis,
                    vgpr=vgpr,
                    experiment_id=self.experiment.experiment_id if self.experiment else "",
                    gpu_target=self.config.gpu_target,
                )
            except Exception as exc:  # noqa: BLE001 - optional learning boundary
                print(f"  [learning] benchmark recording skipped ({type(exc).__name__})")

        return result

    async def _run_cheap_oracle_gate(
        self,
        iteration: int,
        iter_start: float,
    ) -> IterationResult | None:
        """Reject obviously non-winning candidates before full validation/PMC."""
        if not self.ic.cheap_shapes:
            return None
        self._pending_cheap_ms = None

        print("  [cheap-gate] Running cheap validation gate...")
        timeout = max(10, min(self.ic.time_per_iteration_sec // 6, 60))
        report = await run_validation_pipeline(
            driver_script=self.ic.driver_script,
            shapes=self.ic.cheap_shapes,
            snr_threshold=self.ic.snr_threshold,
            timeout_per_stage=timeout,
            run_speed_stage=False,
            # Bit-exact regression digests are anchored to the production
            # primary shape, not the cheap timing domain. Leave that comparison
            # to the full stage-5 validation.
            max_correctness_stage=(
                min(self.ic.cheap_gate_max_correctness_stage, 4)
                if self.ic.correctness.regression == "bitexact"
                else self.ic.cheap_gate_max_correctness_stage
            ),
            correctness=self.ic.correctness,
        )
        for r in report.results:
            status = "PASS" if r.passed else "FAIL"
            snr_str = f" SNR={r.snr_db:.1f}dB" if r.snr_db is not None else ""
            print(f"  [cheap-gate] Stage {r.stage} {r.stage_name}: {status}{snr_str}")

        correctness_snrs = [
            result.snr_db
            for result in report.results
            if result.kind == "correctness" and result.snr_db is not None
        ]
        snr_db = min(correctness_snrs) if correctness_snrs else None
        if not report.correctness_passed:
            print(f"  [cheap-gate] FAILED at stage {report.failed_stage} — skipping full validation")
            return IterationResult(
                iteration=iteration,
                duration_sec=time.time() - iter_start,
                validation_passed=False,
                validation_summary="Cheap gate:\n" + report.summary(),
                snr_db=snr_db,
                kept=False,
            )

        cheap_primary = self.ic.cheap_shapes.get(
            "primary", self.ic.cheap_shapes.get("minimal", {})
        )
        cheap_result = await bench_wallclock(
            driver_script=self.ic.driver_script,
            driver_args=["--shape", _shape_str(cheap_primary)],
        )
        cheap_ms = cheap_result.get("median_ms")
        if isinstance(cheap_ms, (int, float)) and cheap_ms > 0:
            self._pending_cheap_ms = float(cheap_ms)
        threshold = self.ic.cheap_gate_min_improvement_pct
        cheap_best = self._cheap_best_ms
        best_str = f"{cheap_best:.4f}" if cheap_best is not None else "n/a"
        cheap_str = f"{cheap_ms:.4f}" if isinstance(cheap_ms, (int, float)) else "n/a"

        # Fail open when the pristine cheap baseline could not be measured. It
        # is safer to pay for full validation than compare different shapes or
        # reject against an unknown reference.
        if cheap_best is not None and not _beats_best(cheap_ms, cheap_best, threshold):
            print(
                f"  [cheap-gate] FAIL median={cheap_str} ms vs best={best_str} ms "
                f"(need >{threshold:.2f}% improvement) — skipping full validation/PMC"
            )
            return IterationResult(
                iteration=iteration,
                duration_sec=time.time() - iter_start,
                validation_passed=True,
                validation_summary=(
                    "Cheap gate:\n"
                    + report.summary()
                    + f"\n  Verdict: EARLY REJECT median={cheap_str} ms "
                    + f"vs best={best_str} ms"
                ),
                # This measurement belongs to the cheap shape, not the primary
                # timing domain. Keep it out of best/bench accounting.
                wall_ms=None,
                snr_db=snr_db,
                pmc_diagnosis="cheap gate: no speedup; full validation/PMC skipped",
                kept=False,
                cheap_wall_ms=self._pending_cheap_ms,
            )

        print(
            f"  [cheap-gate] PASS median={cheap_str} ms vs best={best_str} ms "
            f"(>{threshold:.2f}% bar or no cheap anchor) — running full validation"
        )
        return None

    async def run(
        self,
        agent_fn=None,
        on_iteration=None,
        usage=None,
    ) -> list[IterationResult]:
        """Run the autonomous iteration loop.

        Args:
            agent_fn: Async function that modifies the kernel file.
                      Signature: async fn(kernel_path, experiment_history) -> rationale
                      If None, runs validation/bench only (for testing the pipeline).
            on_iteration: Callback after each iteration for logging/display.
            usage: Optional ``UsageAccumulator`` the agent_fn folds each query's
                   token spend into. When given, the run's total is persisted
                   onto the experiment record and exposed as ``self.llm_usage``.

        Returns:
            List of all iteration results.
        """
        import functools
        global print
        print = functools.partial(print, flush=True)

        self.start_time = time.time()
        self.results = []

        if agent_fn is not None and self._workspace_has_changes():
            raise RuntimeError(
                "autonomous loop requires a clean workspace before agent edits"
            )

        # Create experiment
        self.experiment = self.tracker.create(
            task_id=Path(self.ic.kernel_file).stem,
            backend=self.ic.backend,
            fellow=self.ic.fellow,
            description=f"Autonomous optimization of {self.ic.kernel_file}",
            target_wall_ms=self.ic.target_wall_ms,
            baseline_wall_ms=self.ic.baseline_wall_ms,
            noise_floor_pct=self.ic.noise_floor_pct,
        )

        # Create or switch to working branch
        result = self._git("checkout", "-b", self.ic.git_branch)
        if "already exists" in result:
            self._git("checkout", self.ic.git_branch)

        print("Starting autonomous iteration loop")
        print(f"  Kernel: {self.ic.kernel_file}")
        print(f"  Target: {self.ic.target_wall_ms} ms")
        print(f"  Budget: {self.ic.max_iterations} iterations / {self.ic.max_time_hours}h")
        print(f"  Experiment: {self.experiment.experiment_id}")
        print()
        self._seed_tried_from_experiments()

        # Anchor speedup reporting. If the task didn't supply a baseline, bench
        # the pristine kernel once before the agent touches it — otherwise the
        # experiment reports speedup=None ("no perf uplift" in `list`/`report`).
        if self.ic.baseline_wall_ms is None:
            print("Measuring baseline on unmodified kernel...")
            baseline_ms = await self._measure_baseline()
            if baseline_ms is not None:
                self.ic.baseline_wall_ms = baseline_ms
                self.experiment.baseline_wall_ms = baseline_ms
                self.tracker.set_baseline(self.experiment.experiment_id, baseline_ms)
                print(f"  Baseline: {baseline_ms:.3f} ms\n")
            else:
                print("  Baseline measurement skipped — speedup falls back to first iteration\n")

        # Anchor the keep/revert threshold to the baseline. Without this,
        # best_wall_ms starts at None and iteration 1 is kept unconditionally —
        # even a change that's slower than baseline gets "KEEP — NEW BEST".
        if self.ic.baseline_wall_ms is not None:
            self.best_wall_ms = self.ic.baseline_wall_ms

        # Phase 2: if a known-good config exists, start from it and anchor the
        # keep/revert bar to known-good so the agent must beat it (not rediscover).
        anchored = await self._warm_start_anchor(self.best_wall_ms)
        if anchored is not None:
            self.best_wall_ms = anchored

        # Validate the exact baseline that candidates will replace, after any
        # warm-start override has been applied.  Bit-exact tasks also capture
        # the baseline output digests here; without them candidate validation
        # cannot prove that a refactor preserved outputs.
        if self.ic.correctness.active:
            print("Validating baseline correctness contract...")
            await self._validate_baseline_contract()
            if self._baseline_contract_failure:
                print(f"  Baseline contract FAILED: {self._baseline_contract_failure}")
            else:
                print("  Baseline contract: PASS")

        # A primary-shape win is only safe to KEEP when it does not regress the
        # configured serving range.  Establish those comparison points before
        # the agent can edit the kernel; missing baseline data is fail-closed.
        sweep = sweep_shapes(self.ic.shapes)
        if sweep and not self._baseline_contract_failure:
            print(f"Measuring baseline performance sweep ({len(sweep)} shapes)...")
            measured = await self._measure_sweep()
            missing = sorted(shape for shape, value in measured.items() if value is None)
            if missing:
                self._sweep_preflight_failure = (
                    "baseline performance sweep produced no timing for: "
                    + ", ".join(missing)
                )
                print(f"  Perf sweep FAILED: {self._sweep_preflight_failure}")
            else:
                self._baseline_sweep_ms = {
                    shape: float(value) for shape, value in measured.items() if value is not None
                }
                print(f"  Perf sweep baseline: {len(measured)} shapes")

        if self.ic.cheap_shapes:
            self._cheap_best_ms = await self._measure_cheap_baseline()
            if self._cheap_best_ms is None:
                print("  [cheap-gate] no baseline; admission will fail open")
            else:
                print(f"  [cheap-gate] baseline: {self._cheap_best_ms:.4f} ms")

        # Resolve the device CU count once (probe → knowledge base) BEFORE the baseline
        # profile, so the occupancy diagnosis uses the real CU count from iteration 1.
        await self._resolve_cu_count()

        # Profile the pristine baseline once so iteration 1 is also steered toward
        # the right bottleneck axis (compute vs memory). A task can make this a
        # preflight requirement so an invalid profile cannot consume an LLM turn.
        try:
            base_pmc = await profile_pmc(
                driver_script=self.ic.driver_script,
                driver_args=["--shape", _shape_str(self.ic.shapes.get("primary", {}))],
                cu_count=self._cu_count,
                execution_mode=self.ic.pmc_execution_mode,
                counter_set=self.ic.pmc_counter_set,
                kernel_filter=self.ic.pmc_kernel_filter,
                environment=self.ic.pmc_environment,
            )
            base_kernels = (
                base_pmc.get("analysis_kernels")
                or base_pmc.get("kernels")
                or []
            )
            if base_pmc.get("success") and base_kernels:
                self._pmc_evidence = _pmc_prompt_evidence_set(base_kernels)
                diag = base_kernels[0].get("diagnosis", "")
                hint = _bottleneck_directive(diag)
                if hint:
                    self._pmc_hint = hint
                    print(f"  [pmc] baseline: {diag}")
            else:
                message = str(base_pmc.get("message") or "no target-kernel counters")
                print(f"  [pmc] baseline unavailable: {message}")
                if not base_pmc.get("success") and not self.ic.pmc_required:
                    self._pmc_off = message
                    print(f"  [pmc] off for this campaign: the baseline profile failed ({message})")
                if self.ic.pmc_required:
                    self._pmc_preflight_failure = (
                        "required baseline PMC did not capture the target kernel: "
                        + message
                    )
        except Exception as exc:  # noqa: BLE001 - optional profiler boundary
            if self.ic.pmc_required:
                self._pmc_preflight_failure = (
                    f"required baseline PMC failed: {type(exc).__name__}: {exc}"
                )
            else:
                print(f"  [pmc] baseline skipped ({type(exc).__name__})")

        # Baseline HEAD is the initial rollback checkpoint for valley-crossing.
        try:
            self._last_kept_commit = self._git("rev-parse", "HEAD")
        except OSError:
            self._last_kept_commit = None

        iteration = 0
        while True:
            iteration += 1

            # Check termination conditions
            if self._baseline_contract_failure:
                self.termination_reason = "correctness_preflight_failed"
                print(
                    "\nCORRECTNESS PREFLIGHT FAILED: "
                    f"{self._baseline_contract_failure}"
                )
                break
            if self._sweep_preflight_failure:
                self.termination_reason = "perf_sweep_preflight_failed"
                print(f"\nPERF SWEEP PREFLIGHT FAILED: {self._sweep_preflight_failure}")
                break
            if self._pmc_preflight_failure:
                self.termination_reason = "pmc_preflight_failed"
                print(f"\nPMC PREFLIGHT FAILED: {self._pmc_preflight_failure}")
                break
            if self._is_gate_met():
                self.termination_reason = "gate_met"
                print(f"\nGATE MET at iteration {iteration}: {self.best_wall_ms:.3f} ms")
                break
            if self._is_budget_exhausted():
                self.termination_reason = "budget_exhausted"
                print(f"\nBUDGET EXHAUSTED after {iteration - 1} iterations")
                break
            if self._is_plateaued():
                # Roofline-aware stop: a shallow plateau only stops us when the best
                # is near its MAF roofline. Far below it, demand a deeper plateau so the
                # agent keeps proposing across a deceptive plateau instead of settling early.
                frac = self._roofline_frac()
                streak = self._plateau_streak()
                if should_stop_on_plateau(frac, streak,
                                          shallow_window=self.ic.plateau_window,
                                          deep_window=self.ic.plateau_deep_window):
                    self.termination_reason = "plateaued"
                    print(f"\nPLATEAUED after {iteration - 1} iterations "
                          f"({plateau_reason(frac, streak)})")
                    break
                else:
                    print(f"  [roofline] {plateau_reason(frac, streak)} — continuing "
                          f"(deep window {self.ic.plateau_deep_window})")
                    # Steer the next proposal to a different basin + untried levers.
                    self._set_diversify_hint()
                    print(f"  [diversify] {self._diversify_hint[:120]}")

            print(f"--- Iteration {iteration} "
                  f"(best: {self.best_wall_ms:.3f} ms, "
                  f"remaining: {self._time_remaining()/60:.0f} min) ---"
                  if self.best_wall_ms else f"--- Iteration {iteration} ---")

            # Agent proposes modification
            diff_text = ""
            candidate_fp = ""
            changed_lines = 0
            self._candidate_changed_files = set()
            if agent_fn is not None:
                print("  [agent] Querying agent for kernel modification...")
                history = "\n".join(
                    _compact_history_entry(r) for r in self.results[-5:]
                )
                # Persistent dead-end list + any gate feedback from last iteration,
                # so the agent stops repeating reverted changes / ungrounded edits.
                tried_block = self._tried.as_prompt_block()
                if tried_block:
                    history = f"{tried_block}\n{history}"
                if self._gate_feedback:
                    history = f"[GATE] {self._gate_feedback}\n{history}"
                    self._gate_feedback = ""
                if self._require_structural_rewrite:
                    history = (
                        f"[SEARCH POLICY] "
                        f"{_structural_escalation_directive(self.ic.small_change_max_diff_lines)}\n"
                        f"{history}"
                    )
                # Prepend the profiler-derived bottleneck directive so the agent
                # optimizes the right axis (memory vs compute) rather than the
                # most common wrong guess.
                if self._pmc_hint:
                    history = f"[PROFILER DIRECTIVE] {self._pmc_hint}\n{history}"
                if self._pmc_evidence:
                    history = f"[PROFILER EVIDENCE] {self._pmc_evidence}\n{history}"
                # Close the roofline feedback loop — quantify how far the current best
                # is from the MAF floor and name the in-kernel lever, every iteration. Forge
                # computes this and previously only printed it in the post-run report.
                if self.ic.use_steering:
                    if (
                        self._kernel_roofline is not None
                        and self._kernel_roofline[0] == self.best_wall_ms
                    ):
                        history = (
                            f"[ENGINEERING ROOFLINE] "
                            f"{gap_directive(self._kernel_roofline[1])}\n{history}"
                        )
                    _rf = self._roofline_analysis()
                    _rfd = roofline_directive(_rf, cu_count=self._cu_count) if _rf else ""
                    if _rfd:
                        history = f"[ROOFLINE] {_rfd}\n{history}"
                # A plateau injected a one-shot basin-switch directive; consume it.
                if self._diversify_hint:
                    history = f"[DIVERSIFY] {self._diversify_hint}\n{history}"
                    self._diversify_hint = ""
                # While a valley-crossing plan is held, tell the agent it is mid-rewrite
                # so it drives the rewrite to completion instead of drifting to a new tweak.
                if self._explore_hint:
                    history = f"[VALLEY-CROSSING] {self._explore_hint}\n{history}"
                    self._explore_hint = ""
                try:
                    rationale = await self._agent_for_iteration(agent_fn, history)
                    print(f"  [agent] turn took {self._last_agent_wall_s:.0f}s")
                    print(f"  [agent] Rationale: {rationale[:200]}")
                except Exception as e:  # noqa: BLE001 - agent execution boundary
                    self._restore_uncommitted_workspace()
                    error_detail = f"{type(e).__name__}: {e!r}"
                    print(
                        f"  [agent] ERROR after {self._last_agent_wall_s:.0f}s: "
                        f"{error_detail}"
                    )
                    # Record the failed attempt so it counts toward max_iterations
                    # — otherwise a persistent agent error loops until the time
                    # budget instead of stopping after the iteration budget.
                    result = IterationResult(
                        iteration=iteration,
                        duration_sec=self._last_agent_wall_s,
                        validation_passed=False,
                        validation_summary=f"agent_fn error: {error_detail}",
                        kept=False,
                        candidate_created=False,
                        admission_passed=False,
                        admission_status="agent_error",
                    )
                    self._ensure_tracked(result)
                    self._append_result(result)
                    continue

                if not self._workspace_has_changes():
                    no_candidate_status = str(
                        getattr(agent_fn, "no_candidate_status", "") or "no_change"
                    )
                    print(
                        "  [agent] No code change proposed; skipping commit/validation "
                        f"({no_candidate_status})"
                    )
                    result = IterationResult(
                        iteration=iteration,
                        duration_sec=self._last_agent_wall_s,
                        validation_passed=False,
                        validation_summary=(
                            f"agent produced no candidate: {no_candidate_status}"
                        ),
                        kept=False,
                        agent_rationale=rationale,
                        candidate_created=False,
                        admission_passed=False,
                        admission_status=no_candidate_status,
                    )
                    self._ensure_tracked(result)
                    self._append_result(result)
                    continue

                commit_hash = self._git_commit(
                    f"iter-{iteration}: {rationale[:72]}"
                )
                print(f"  [agent] Committed: {commit_hash[:8]}")

                # ── KB grounding + PMC-axis gate (Phase 1) ──
                # Only the flat read-capturing agent (make_agent_fn) exposes reads;
                # trio has its own grounding gate, so skip this one for it.
                captures_reads = hasattr(agent_fn, "reads_this_call")
                reads = list(getattr(agent_fn, "reads_this_call", []) or [])
                backend = self.experiment.backend if self.experiment else ""
                try:
                    diff_text = self._git(
                        "diff", f"{commit_hash}~1", commit_hash
                    ) if commit_hash else ""
                    self._candidate_changed_files = set(
                        self._git(
                            "diff", "--name-only", f"{commit_hash}~1", commit_hash
                        ).splitlines()
                    ) if commit_hash else set()
                except OSError:
                    diff_text = ""
                    self._candidate_changed_files = set()
                candidate_fp = diff_fingerprint(diff_text)
                changed_lines = _changed_diff_lines(diff_text)
                repeated_reason = (
                    self._tried.repeated_diff_reason(candidate_fp)
                    if self.ic.reject_repeated_candidates
                    else None
                )
                if repeated_reason:
                    self._git_revert_last()
                    reason = f"exact candidate replay; prior result: {repeated_reason}"
                    self._tried.record(
                        change_signature(rationale, diff_text), reason, candidate_fp
                    )
                    print("  [ADMISSION] exact reverted candidate replay — skipped GPU validation")
                    result = IterationResult(
                        iteration=iteration,
                        duration_sec=0.0,
                        validation_passed=False,
                        validation_summary=reason,
                        kept=False,
                        commit_hash="",
                        agent_rationale=rationale,
                        candidate_created=True,
                        admission_passed=False,
                        admission_status="duplicate",
                        candidate_fingerprint=candidate_fp,
                        changed_lines=changed_lines,
                        revert_reason=reason,
                    )
                    if self.experiment is not None:
                        tracked = self.tracker.log_iteration(
                            self.experiment.experiment_id,
                            config={"iteration": iteration},
                            decision="REVERT",
                            revert_reason=reason,
                            agent_rationale=rationale,
                            candidate_fingerprint=candidate_fp,
                            changed_lines=changed_lines,
                            admission_status="duplicate",
                        )
                        result.tracker_iteration_id = tracked.iteration_id
                    self._append_result(result)
                    continue
                rewrite_reason = str(
                    getattr(agent_fn, "last_rewrite_reason", "") or ""
                ).strip()
                if (
                    self._require_structural_rewrite
                    and _is_small_change_diff(
                        diff_text, self.ic.small_change_max_diff_lines
                    )
                    and not rewrite_reason
                ):
                    self._git_revert_last()
                    self._tried.record(
                        change_signature(rationale, diff_text),
                        "small edit rejected after local-tweak plateau; "
                        "structural rewrite required",
                        candidate_fp,
                    )
                    self._gate_feedback = _structural_escalation_directive(
                        self.ic.small_change_max_diff_lines
                    )
                    print(
                        "  [ESCALATE] small edit rejected before validation — "
                        "structural rewrite required"
                    )
                    result = IterationResult(
                        iteration=iteration,
                        duration_sec=0.0,
                        validation_passed=False,
                        validation_summary=(
                            "small edit rejected before validation: "
                            "structural rewrite required after local-tweak plateau"
                        ),
                        kept=False,
                        commit_hash="",
                        agent_rationale=rationale,
                        candidate_created=True,
                        admission_passed=False,
                        admission_status="structural_required",
                        candidate_fingerprint=candidate_fp,
                        changed_lines=changed_lines,
                    )
                    if self.experiment is not None:
                        tracked = self.tracker.log_iteration(
                            self.experiment.experiment_id,
                            config={"iteration": iteration},
                            decision="REVERT",
                            revert_reason=result.validation_summary,
                            agent_rationale=rationale,
                            candidate_fingerprint=candidate_fp,
                            changed_lines=changed_lines,
                            admission_status="structural_required",
                        )
                        result.tracker_iteration_id = tracked.iteration_id
                    self._append_result(result)
                    continue
                # Accumulate which lever families / microarch knobs the current
                # candidate exercises, so a later plateau can steer to an untried basin.
                try:
                    _src = Path(self.ic.kernel_file).read_text()
                    self._tried_families |= detect_lever_families(_src)
                    self._attempted_levers |= detect_microarch_levers(_src)
                except OSError:
                    print("  [admission] source scan skipped (read failed)")
                if backend and captures_reads:
                    gaps = grounding_gaps(backend, reads, self.config.knowledge_dir)
                    if gaps:
                        names = ", ".join(Path(g).name for g in gaps)
                        if self.ic.enforce_grounding and commit_hash:
                            self._git_revert_last()
                            self._tried.record(
                                change_signature(rationale, diff_text),
                                "ungrounded (skipped hazard files)",
                                candidate_fp,
                            )
                            self._gate_feedback = (
                                f"Read {names} BEFORE your next edit — the last edit "
                                "was reverted for skipping the hazard files.")
                            print(f"  [GATE] ungrounded edit — reverted (missing {names})")
                            self._append_result(IterationResult(
                                iteration=iteration, duration_sec=0.0,
                                validation_passed=False,
                                validation_summary=f"ungrounded: did not read {names}",
                                kept=False, commit_hash="", agent_rationale=rationale,
                                candidate_created=True,
                                admission_passed=False,
                                admission_status="grounding",
                                candidate_fingerprint=candidate_fp,
                                changed_lines=changed_lines,
                            ))
                            continue
                        print(f"  [GATE-WARN] ungrounded edit — did not read {names}")
                # PMC-axis conflict is advisory (levers overlap) — surface as feedback.
                axis_warn = pmc_axis_conflict(self._pmc_hint or "", diff_text)
                if axis_warn:
                    self._gate_feedback = axis_warn
                    print(f"  [GATE-WARN] {axis_warn}")
            else:
                commit_hash = ""
                rationale = "no-agent (baseline measurement)"

            # Best BEFORE this iteration — run_one_iteration updates best_wall_ms
            # in place, so capture it here for a correct improvement-over-best %.
            prev_best = self.best_wall_ms

            # Run validation + bench
            result = await self.run_one_iteration(iteration)
            result.commit_hash = commit_hash
            result.agent_rationale = rationale
            result.candidate_created = bool(commit_hash)
            coverage_rejected = (
                "correctness coverage" in result.validation_summary
                or "covering checks" in result.validation_summary
            )
            result.admission_passed = bool(commit_hash) and not coverage_rejected
            result.admission_status = (
                "uncovered_edit"
                if coverage_rejected
                else ("admitted" if commit_hash else "baseline")
            )
            result.candidate_fingerprint = candidate_fp
            result.changed_lines = changed_lines
            self._ensure_tracked(result)

            # Keep or revert — detailed verdict
            elapsed = result.duration_sec
            _backend = self.experiment.backend if self.experiment else ""
            _ms = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"
            if not result.validation_passed:
                tag = self._handle_nonimproving(self._explore.on_invalid(), commit_hash)
                if tag != "HOLD" and commit_hash:
                    # Only banish the change from future attempts if we actually undid it.
                    self._tried.record(
                        change_signature(rationale, diff_text),
                        f"validation failed: {(result.validation_summary or '').splitlines()[-1][:60] if result.validation_summary else 'invalid'}",
                        candidate_fp,
                    )
                    self._record_skill_outcome(rationale, _backend, success=False)
                if tag == "HOLD":
                    self._enter_hold(result, elapsed, "invalid step held — pursuing a rewrite")
                else:
                    result.revert_reason = (
                        f"validation failed: "
                        f"{result.validation_summary.splitlines()[-1][:120] if result.validation_summary else 'invalid'}"
                    )
                    print(f"  [{tag}] Validation failed ({elapsed:.0f}s)")
                    print(f"           {result.validation_summary.splitlines()[-1] if result.validation_summary else ''}")
            elif not result.kept and commit_hash:
                tag = self._handle_nonimproving(self._explore.on_valid_not_improved(), commit_hash)
                if tag != "HOLD":
                    result.revert_reason = (
                        f"no speedup ({_ms(result.wall_ms)}ms ≥ best {_ms(self.best_wall_ms)}ms)"
                    )
                    self._tried.record(
                        change_signature(rationale, diff_text),
                        result.revert_reason,
                        candidate_fp,
                    )
                    self._record_skill_outcome(rationale, _backend, success=False)
                    print(f"  [{tag}] wall_ms={_ms(result.wall_ms)} not better than "
                          f"best={_ms(self.best_wall_ms)} ({elapsed:.0f}s)")
                    self._update_small_change_plateau(diff_text)
                    # Explore exhausted near this optimum: stop churning
                    # same-basin plans and switch lever family so the freed budget is productive.
                    if self._explore.exhausted and not self._diversify_hint:
                        self._set_diversify_hint()
                        print(f"  [explore-plateau] {self._explore.stop_after_rollbacks} rollbacks "
                              f"near best — switching basin instead of re-exploring")
                else:
                    self._enter_hold(result, elapsed,
                                     f"wall_ms={_ms(result.wall_ms)} held — crossing a valley")
            elif result.kept:
                # A genuine best closes any open valley-crossing plan and becomes the new
                # rollback checkpoint.
                self._small_no_gain_streak = 0
                self._require_structural_rewrite = False
                if result.cheap_wall_ms is not None:
                    self._cheap_best_ms = result.cheap_wall_ms
                self._explore.on_improved()
                if commit_hash:
                    self._last_kept_commit = commit_hash
                self._plan_checkpoint = None
                improvement = ""
                pct = 0.0
                # Improvement over the previous BEST (not the previous iteration,
                # which may have been a reverted, slower run) — drives skill minting.
                if prev_best and result.wall_ms:
                    pct = (prev_best - result.wall_ms) / prev_best * 100
                    improvement = f" ({pct:+.1f}% vs best)"
                snr_str = f" SNR={result.snr_db:.1f}dB" if result.snr_db is not None else ""
                print(f"  [KEEP]   wall_ms={_ms(result.wall_ms)} ms — NEW BEST{improvement}{snr_str} ({elapsed:.0f}s)")
                # Skill learning (Phase 5.1): credit the skills this change used; a
                # big win matching no known skill is captured as a new one.
                if commit_hash and _backend and self.evolver is not None:
                    try:
                        applied, minted = self.evolver.on_kept_iteration(
                            rationale, _backend, improvement_pct=pct,
                            experiment_id=self.experiment.experiment_id if self.experiment else "",
                            pmc_diagnosis=result.pmc_diagnosis,
                            context={"iteration": iteration, "wall_ms": result.wall_ms},
                        )
                        if applied:
                            print(f"  [SKILL] credited: {', '.join(applied)}")
                        if minted:
                            print(f"  [SKILL] captured new skill: {minted}")
                    except Exception as e:  # noqa: BLE001 - optional learning boundary
                        print(f"  [SKILL] recording skipped ({e})")
            else:
                print(f"  [SKIP]   wall_ms={result.wall_ms} ({elapsed:.0f}s)")

            self._append_result(result)
            if self.experiment is not None and agent_fn is not None:
                try:
                    self.tracker.update_iteration(
                        self.experiment.experiment_id,
                        result.tracker_iteration_id or result.iteration,
                        agent_rationale=result.agent_rationale,
                        revert_reason=result.revert_reason,
                        candidate_fingerprint=result.candidate_fingerprint,
                        changed_lines=result.changed_lines,
                        admission_status=result.admission_status,
                    )
                except Exception as exc:  # noqa: BLE001 - tracker must not stop the loop
                    print(f"  [tracker] iteration update failed ({type(exc).__name__})")

            if on_iteration:
                on_iteration(result)

        # Persist the run's total LLM token spend onto the experiment record so
        # external callers (and `kernel-agents show`) can read the token cost.
        if usage is not None:
            try:
                self.llm_usage = usage.totals()
                if self.experiment and self.llm_usage.get("calls"):
                    self.tracker.set_llm_usage(
                        self.experiment.experiment_id, self.llm_usage,
                    )
            except Exception as exc:  # noqa: BLE001 - accounting must not mask results
                print(f"  [usage] persistence skipped ({type(exc).__name__})")

        # Auto-evolve: run post-experiment learning
        if self.experiment:
            try:
                # Tracker writes replace the persisted Experiment object; reload
                # the completed record so postmortem sees every iteration and
                # its retained PMC instead of the empty object created at start.
                self.experiment = self.tracker.mark_complete(
                    self.experiment.experiment_id
                )
            except Exception as exc:  # noqa: BLE001 - completion hooks are optional
                print(f"  [tracker] completion update failed ({type(exc).__name__})")
            if self.evolver is not None:
                try:
                    learned = self.evolver.on_experiment_complete(self.experiment)
                    if learned.get("lessons"):
                        print(f"  Lessons learned: {len(learned['lessons'])}")
                    if learned.get("transfer_rules"):
                        print(f"  Transfer rules discovered: {len(learned['transfer_rules'])}")
                except Exception as exc:  # noqa: BLE001 - optional learning boundary
                    print(f"  [learning] post-experiment step skipped ({type(exc).__name__})")

        # Explore keep-best on exit: greedy mode keeps HEAD == best via revert, but an
        # explore plan HOLDs commits, so if the run ended mid-plan (e.g. BUDGET EXHAUSTED during
        # a valley crossing) the on-disk kernel is a held, non-best (possibly broken) state.
        # Restore HEAD to the last kept-best commit so we never ship / re-verify a held kernel.
        if self.ic.explore_mode and self._last_kept_commit:
            try:
                head = self._git("rev-parse", "HEAD")
                if needs_best_restore(self.ic.explore_mode, head, self._last_kept_commit):
                    self._git_reset_hard(self._last_kept_commit)
                    print(f"  [keep-best] restored best-kept commit "
                          f"{self._last_kept_commit[:8]} (was on a held explore state {head[:8]})")
            except OSError as e:
                print(f"  [keep-best] restore skipped ({type(e).__name__})")

        # Re-verify the tracked best: its wall_ms may be a noise-favorable single
        # sample. Re-measure the on-disk best (HEAD == best after the restore above) and report
        # the authoritative median so the headline speedup isn't noise-inflated. Skip entirely
        # when nothing was ever kept — best_wall_ms is then just the anchored baseline, so there
        # is no inflated speedup to de-noise and 3 re-benches would be pure waste.
        if self.best_wall_ms is not None and any(r.kept for r in self.results):
            try:
                reverify_samples = []
                for _ in range(3):
                    r = await bench_wallclock(
                        driver_script=self.ic.driver_script,
                        driver_args=["--shape", _shape_str(self.ic.shapes.get("primary", {}))],
                    )
                    m = r.get("median_ms")
                    if m:
                        reverify_samples.append(m)
                reverify_ms = statistics.median(reverify_samples) if reverify_samples else None
                auth, inflated = _reconcile_best(self.best_wall_ms, reverify_ms, self.ic.noise_floor_pct)
                if inflated:
                    print(f"  [reverify] tracked best {self.best_wall_ms:.4f} ms was "
                          f"noise-inflated; authoritative re-measured best = {auth:.4f} ms")
                if auth is not None:
                    self.best_wall_ms = auth
            except Exception as e:  # noqa: BLE001 - optional benchmark boundary
                print(f"  [reverify] skipped ({type(e).__name__})")

        # Final report
        total_time = time.time() - self.start_time
        self.active_wall_s = total_time
        kept_count = sum(1 for r in self.results if r.kept)
        print(f"\n{'='*60}")
        print("Autonomous loop complete")
        print(f"  Iterations: {len(self.results)}")
        candidate_count = sum(result.candidate_created for result in self.results)
        print(f"  Kept: {kept_count}, Reverted: {candidate_count - kept_count}")
        print(f"  Best wall_ms: {self.best_wall_ms}")
        print(f"  Total time: {total_time/60:.1f} minutes")
        if self.ic.baseline_wall_ms and self.best_wall_ms:
            print(f"  Speedup: {self.ic.baseline_wall_ms / self.best_wall_ms:.3f}x")
        if self.llm_usage.get("calls"):
            if self.llm_usage.get("cost_available") is False:
                print(f"  LLM spend: {self.llm_usage['input_tokens']:,} in / "
                      f"{self.llm_usage['output_tokens']:,} out tokens "
                      f"({self.llm_usage['calls']} calls; cost unavailable)")
            else:
                print(f"  LLM spend: {self.llm_usage['input_tokens']:,} in / "
                      f"{self.llm_usage['output_tokens']:,} out tokens, "
                      f"${self.llm_usage['total_cost_usd']:.2f} "
                      f"({self.llm_usage['calls']} calls)")
        # Per-run effort accounting: print + persist onto the experiment record.
        effort = summarize_effort(self.results, self.llm_usage, total_time)
        print(f"  Effort: {format_effort(effort)}")
        if self.experiment:
            try:
                self.tracker.set_effort(self.experiment.experiment_id, effort)
            except Exception as exc:  # noqa: BLE001 - reporting must still complete
                print(f"  [tracker] effort persistence failed ({type(exc).__name__})")
        print(f"  Experiment: {self.experiment.experiment_id}")

        self._restore_env()   # undo any warm-start config override (no cross-run leak)
        return self.results


def _shape_str(shape: dict) -> str:
    """Convert shape dict to CLI argument string."""
    if not shape:
        return "default"
    return ",".join(f"{k}={v}" for k, v in shape.items())


def _beats_best(wall_ms: float | None, best: float | None,
                noise_pct: float) -> bool:
    """True if ``wall_ms`` beats ``best`` by MORE than the noise floor.

    The first measurement (best is None) is always accepted. Otherwise a new
    time must be below ``best * (1 - noise_pct/100)`` so noise-level jitter is
    not mistaken for a real speedup.
    """
    if wall_ms is None:
        return False
    if best is None:
        return True
    return wall_ms < best * (1.0 - noise_pct / 100.0)


def _changed_diff_lines(diff_text: str) -> int:
    """Count changed source lines in a unified diff, excluding diff metadata."""
    total = 0
    for line in (diff_text or "").splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line.startswith(("+", "-")):
            total += 1
    return total


def _is_small_change_diff(diff_text: str, max_changed_lines: int) -> bool:
    """True when a diff is small enough to be considered a local tweak."""
    if max_changed_lines <= 0:
        return False
    changed = _changed_diff_lines(diff_text)
    return 0 < changed <= max_changed_lines


def _structural_escalation_directive(max_changed_lines: int) -> str:
    return (
        "Automatic escalation: repeated small, correctness-passing edits did not "
        "clear the speed gate. This is binding, not advisory. The next edit must "
        "be one structural rewrite that changes dataflow, producer/combine "
        "contract, partial rows, launch geometry, or measurable HBM/LDS traffic. "
        f"A local diff of <= {max_changed_lines} changed lines for scalar/address/"
        "LDS/shuffle cleanup will be rejected before validation. A concise diff is "
        "still valid when it replaces a structural dataflow term; patch-only agents "
        "must state that mechanism in rewrite_reason. If no structural lever is "
        "justified, return an empty patch."
    )


def _candidate_reverify_decision(
    samples_ms: list[float | None],
    best_ms: float | None,
    noise_pct: float,
    *,
    required_repeats: int = 1,
) -> tuple[float | None, bool]:
    """Decide KEEP from candidate re-measurements.

    ``samples_ms`` includes the first bench plus any KEEP-before-reverify
    samples.  The median, not the best observed value, is authoritative so a
    single lucky low-latency sample does not bank a false improvement.
    """
    samples = [
        float(sample)
        for sample in samples_ms
        if isinstance(sample, (int, float)) and sample > 0
    ]
    if len(samples) < max(1, required_repeats):
        return (statistics.median(samples) if samples else None), False
    confirmed_ms = statistics.median(samples)
    return confirmed_ms, _beats_best(confirmed_ms, best_ms, noise_pct)


def _reconcile_best(tracked_ms: float | None, reverify_ms: float | None,
                    noise_pct: float) -> tuple[float | None, bool]:
    """Reconcile the loop's tracked best with a fresh re-measurement of the same kernel.

    The tracked best can be noise-inflated (the loop kept a noise-favorable low sample on
    these ~5-60us kernels). The re-measured median is authoritative. Returns
    ``(authoritative_ms, was_inflated)`` where ``was_inflated`` is True iff the re-measure is
    slower than the tracked best by MORE than the noise floor.
    """
    if reverify_ms is None or reverify_ms <= 0:
        return tracked_ms, False
    if tracked_ms is None:
        return reverify_ms, False
    inflated = reverify_ms > tracked_ms * (1.0 + noise_pct / 100.0)
    return reverify_ms, inflated


def _bottleneck_directive(pmc: str) -> str:
    """Turn a PMC bottleneck diagnosis into an explicit, actionable directive.

    The #1 cause of wasted iterations is the agent making compute-side edits
    (MFMA tile sizes, num_warps) on a memory-bound kernel. Steering it to the
    correct axis is the highest-leverage hint we can give.
    """
    p = (pmc or "").lower()
    if "occupancy" in p:
        return "Kernel is OCCUPANCY-BOUND. Highest-leverage lever: " + concurrency_lever()
    if "memory" in p:
        return "Kernel is MEMORY-BOUND. " + MEMORY_LEVER + " Compute-side (MFMA / num_warps) tweaks will not help."
    if "compute" in p or "mfma" in p:
        return "Kernel is COMPUTE-BOUND. " + COMPUTE_LEVER
    if "spill" in p or "register" in p:
        return ("Register spills reported. Reduce live registers: smaller tiles, "
                "fewer in-flight accumulators, lower num_stages.")
    return ""


def _pmc_prompt_evidence(pmc_kernel: dict) -> str:
    """Serialize the complete merged PMC kernel record for the next agent turn."""
    evidence = {
        key: pmc_kernel[key]
        for key in (
            "name",
            "diagnosis",
            "duration_ns",
            "workgroups",
            "wait_mfma_ratio",
            "mfma_busy_pct",
            "lds_bank_conflict_pct",
            "counters",
        )
        if key in pmc_kernel
    }
    return json.dumps(evidence, sort_keys=True, separators=(",", ":"), default=str)


def _pmc_prompt_evidence_set(pmc_kernels: list[dict], limit: int = 4) -> str:
    """Serialize every matched pipeline stage, not only the hottest kernel."""
    records = [
        json.loads(_pmc_prompt_evidence(kernel))
        for kernel in pmc_kernels[: max(1, limit)]
    ]
    return json.dumps(
        {"kernels": records},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _structured_hint(pmc_kernel: dict, vgpr, roofline_frac, cu_count: int, arch: str) -> str:
    """Sharper structured directive from raw counters + vgpr.

    Decomposes the compute-bound case (VGPR-ceiling / memory-latency /
    ambiguous-needs-oracle) that the coarse ``_bottleneck_directive`` keyword match
    lumps together — the zone where most tuning iterations are wasted. See
    ``pipeline/bottleneck.py::attribute``.
    """
    c = pmc_kernel.get("counters") or {}
    mfma = sum(
        v
        for k, v in c.items()
        if k.upper().startswith("SQ_INSTS_VALU_MFMA_")
        and "_MOPS_" not in k.upper()
    )
    a = attribute(
        wait_mfma_ratio=pmc_kernel.get("wait_mfma_ratio"),
        workgroups=pmc_kernel.get("workgroups"),
        cu_count=cu_count or 256,
        vgpr=vgpr,
        arch=arch,
        wait_lds=c.get("SQ_WAIT_INST_LDS", 0),
        wait_any=c.get("SQ_WAIT_INST_ANY", 0),
        mfma_count=mfma,
        valu_count=c.get("SQ_INSTS_VALU", 0),
        roofline_frac=roofline_frac,
    )
    parts = [f"[{a.klass}] {a.directive}"]
    if a.next_probe:
        parts.append("NEXT PROBE — " + a.next_probe)
    return "  ".join(parts)


def _compact_history_entry(r: IterationResult) -> str:
    """One-line history entry for the agent prompt — keeps tokens bounded."""
    rat = (r.agent_rationale or "").replace("\n", " ").strip()[:80]
    if not r.validation_passed:
        last = ""
        if r.validation_summary:
            lines = [ln.strip() for ln in r.validation_summary.splitlines() if ln.strip()]
            failed = next((ln for ln in lines if ": FAIL" in ln), None)
            if failed:
                last = failed[:240]
            elif lines:
                last = lines[-1][:60]
        return f"iter {r.iteration} REVERT(validation) last='{last}' rat='{rat}'"
    parts = [f"iter {r.iteration}", "KEEP" if r.kept else "REVERT(perf)"]
    if r.wall_ms is not None:
        parts.append(f"wall={r.wall_ms:.3f}ms")
    if r.snr_db is not None:
        parts.append(f"snr={r.snr_db:.1f}dB")
    if r.vgpr:
        parts.append(f"vgpr={r.vgpr}")
    if r.pmc_diagnosis:
        parts.append(f"pmc='{r.pmc_diagnosis[:40]}'")
    if rat:
        parts.append(f"rat='{rat}'")
    return " ".join(parts)
