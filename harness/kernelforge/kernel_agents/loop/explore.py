# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in valley-crossing for the loop.

The default loop is greedy: it reverts any valid candidate that isn't immediately faster.
That can't land a rewrite whose first steps are *slower or broken* on the way to a faster
end state — split-K is the canonical case: the greedy loop builds it then reverts it because
its first steps regress, capping loop mode below what run mode reaches on big shapes.

Explore mode holds a temporarily-worse but VALID state for up to ``budget`` steps against a
rollback checkpoint, giving the agent room to climb out of a valley. If the plan pays off
(a step finally beats the pre-plan best) the plan closes and we keep; if the budget is
exhausted without payoff we roll the working tree back to the checkpoint. Either way the
shipped result never regresses vs the pre-plan best — the never-regress guarantee is intact.

This module is a pure state machine (no git, no GPU): the loop feeds it the per-candidate
verdict (improved / valid-but-slower / invalid) and executes the returned action.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PlanAction(str, Enum):
    KEEP = "keep"          # new best (plan payoff or normal win) — commit, update best
    HOLD = "hold"          # valid-but-slower within budget — keep the commit, keep exploring
    REVERT = "revert"      # greedy: undo just this one candidate
    ROLLBACK = "rollback"  # plan exhausted without payoff — reset the tree to the checkpoint


@dataclass
class ExplorePlan:
    """Tracks an in-progress valley-crossing plan.

    ``enabled=False`` (default) reproduces the greedy loop exactly: every valid-but-slower
    candidate returns REVERT and no plan is ever entered.
    """

    enabled: bool = False
    budget: int = 3
    # After this many consecutive plans roll back with no KEEP in between, the current best
    # is a strong local optimum and more same-basin plans just burn budget. Stop entering plans
    # until a KEEP resets the streak; the loop turns the freed budget into a basin switch.
    # 0 disables the guard (unbounded plan entry).
    stop_after_rollbacks: int = 2
    _active: bool = False
    _steps_used: int = 0
    _just_started: bool = False
    _rollback_streak: int = 0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def exhausted(self) -> bool:
        """True once consecutive rollbacks hit the cap — the caller should stop relying on
        explore near this optimum (e.g. switch lever family) instead of holding again."""
        return self.stop_after_rollbacks > 0 and self._rollback_streak >= self.stop_after_rollbacks

    @property
    def just_started(self) -> bool:
        """True only for the decision that *opened* the current plan (so the caller can
        record the rollback checkpoint exactly once)."""
        return self._just_started

    @property
    def steps_used(self) -> int:
        return self._steps_used

    def on_improved(self) -> PlanAction:
        """A valid candidate that beat the best — always kept; closes any open plan and clears
        the rollback streak (progress means the basin is worth exploring again)."""
        self._reset()
        self._rollback_streak = 0
        return PlanAction.KEEP

    def on_valid_not_improved(self) -> PlanAction:
        """A valid candidate that did NOT beat the best. In greedy mode: REVERT. In explore
        mode: HOLD up to ``budget`` steps, then ROLLBACK when the budget is exhausted — unless
        we've already exhausted the rollback streak near this optimum, in which case revert
        greedily rather than open yet another doomed same-basin plan."""
        self._just_started = False
        if not self.enabled:
            return PlanAction.REVERT
        if not self._active:
            if self.exhausted:
                return PlanAction.REVERT   # stop opening new plans near this optimum
            self._active = True
            self._steps_used = 1
            self._just_started = True
            return PlanAction.HOLD
        self._steps_used += 1
        if self._steps_used > self.budget:
            self._reset()
            self._rollback_streak += 1
            return PlanAction.ROLLBACK
        return PlanAction.HOLD

    def on_invalid(self) -> PlanAction:
        """An invalid (failed-correctness) candidate. Explore mode tolerates it as a plan
        step (a broken intermediate rewrite state) up to budget; greedy mode reverts."""
        return self.on_valid_not_improved()

    def _reset(self) -> None:
        self._active = False
        self._steps_used = 0
        self._just_started = False


def needs_best_restore(explore_mode: bool, head_commit: str | None,
                       last_kept_commit: str | None) -> bool:
    """Whether the loop must restore HEAD to the best-kept commit before finishing.

    Greedy mode keeps HEAD == best via revert, so this is always False. In explore mode a
    HOLD leaves the candidate's commit in place, so if the run ends mid-plan (e.g. BUDGET
    EXHAUSTED during a valley crossing) HEAD is a held, non-best (possibly broken) state and
    must be reset to the last kept-best commit. No-op when there is no kept commit yet or
    HEAD already is it.
    """
    if not explore_mode or not last_kept_commit or not head_commit:
        return False
    return head_commit != last_kept_commit


def hold_directive(steps_used: int, budget: int, wall_ms: float | None,
                   best_ms: float | None, target_hint: str = "") -> str:
    """Directive injected into the next agent prompt while a valley-crossing plan is held.

    Without it the agent doesn't know it is mid-rewrite and its held steps drift monotonically
    worse instead of converging, so the budget is only a safety leash. This tells the agent to
    COMMIT to finishing the rewrite it started, names the remaining budget, and warns that a
    non-payoff will be rolled back to the last best.
    """
    remaining = max(0, budget - steps_used)
    cur = f"{wall_ms:.4f} ms" if isinstance(wall_ms, (int, float)) else "n/a"
    best = f"{best_ms:.4f} ms" if isinstance(best_ms, (int, float)) else "n/a"
    tgt = f" Target lever: {target_hint}." if target_hint else ""
    return (
        f"You are mid valley-crossing rewrite (step {steps_used}/{budget}) — the current "
        f"kernel ({cur}) is intentionally SLOWER than the best so far ({best}). Do NOT abandon "
        f"or partially revert it; drive THIS rewrite to completion so it beats {best}.{tgt} "
        f"You have {remaining} more held step(s) before it is rolled back to the best. "
        f"Prefer finishing a coherent multi-step change (e.g. a full split-K reduction) over "
        f"a new unrelated tweak."
    )
