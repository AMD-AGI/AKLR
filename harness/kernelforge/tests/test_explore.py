# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for opt-in valley-crossing explore mode.

Default (greedy) must never regress; explore mode must hold a bounded run of
worse/broken states then either keep on payoff or roll back to the checkpoint.
"""

from __future__ import annotations

from kernel_agents.loop.explore import (
    ExplorePlan,
    PlanAction,
    hold_directive,
    needs_best_restore,
)


def test_default_never_enters_plan_and_reverts():
    p = ExplorePlan(enabled=False)
    for _ in range(5):
        assert p.on_valid_not_improved() is PlanAction.REVERT
        assert p.active is False           # never holds a worse state in greedy mode
    assert p.on_invalid() is PlanAction.REVERT


def test_explore_holds_then_keeps_on_payoff():
    p = ExplorePlan(enabled=True, budget=3)
    assert p.on_valid_not_improved() is PlanAction.HOLD    # step 1 (plan opens)
    assert p.just_started is True
    assert p.on_valid_not_improved() is PlanAction.HOLD    # step 2
    assert p.just_started is False
    assert p.on_improved() is PlanAction.KEEP              # valley crossed
    assert p.active is False and p.steps_used == 0         # plan closed


def test_explore_rolls_back_when_budget_exhausted():
    p = ExplorePlan(enabled=True, budget=2)
    assert p.on_valid_not_improved() is PlanAction.HOLD    # 1
    assert p.on_valid_not_improved() is PlanAction.HOLD    # 2 (== budget, still hold)
    assert p.on_valid_not_improved() is PlanAction.ROLLBACK  # 3 > budget
    assert p.active is False and p.steps_used == 0         # plan closed on rollback


def test_just_started_fires_exactly_once_per_plan():
    p = ExplorePlan(enabled=True, budget=3)
    p.on_valid_not_improved()
    assert p.just_started is True          # opening step
    p.on_valid_not_improved()
    assert p.just_started is False
    # after a payoff + a new valley, just_started fires again
    p.on_improved()
    p.on_valid_not_improved()
    assert p.just_started is True


def test_invalid_steps_count_toward_budget():
    # A rewrite's first drafts may fail correctness; explore tolerates them up to budget.
    p = ExplorePlan(enabled=True, budget=2)
    assert p.on_invalid() is PlanAction.HOLD
    assert p.on_invalid() is PlanAction.HOLD
    assert p.on_invalid() is PlanAction.ROLLBACK


def test_improved_without_active_plan_just_keeps():
    p = ExplorePlan(enabled=True, budget=3)
    assert p.on_improved() is PlanAction.KEEP
    assert p.active is False


def test_budget_one_holds_once_then_rolls_back():
    p = ExplorePlan(enabled=True, budget=1)
    assert p.on_valid_not_improved() is PlanAction.HOLD
    assert p.on_valid_not_improved() is PlanAction.ROLLBACK


def test_hold_directive_tells_agent_it_is_mid_rewrite():
    d = hold_directive(steps_used=2, budget=3, wall_ms=0.041, best_ms=0.031)
    assert "step 2/3" in d
    assert "0.0410" in d and "0.0310" in d          # current (slower) vs best
    assert "1 more held step" in d                  # remaining budget surfaced
    assert "do not abandon" in d.lower() or "not abandon" in d.lower()


def test_hold_directive_names_target_lever_when_given():
    d = hold_directive(1, 3, 0.05, 0.03, target_hint="split-K reduction")
    assert "split-K reduction" in d


def _rollback_once(p, budget):
    """Drive one full plan to ROLLBACK (budget+1 non-improving steps)."""
    for _ in range(budget + 1):
        a = p.on_valid_not_improved()
    return a


def test_stops_opening_plans_after_consecutive_rollbacks():
    p = ExplorePlan(enabled=True, budget=2, stop_after_rollbacks=2)
    assert _rollback_once(p, 2) is PlanAction.ROLLBACK   # rollback #1
    assert not p.exhausted
    assert _rollback_once(p, 2) is PlanAction.ROLLBACK   # rollback #2 -> cap hit
    assert p.exhausted
    # now a new non-improving candidate must NOT open a plan — greedy revert instead
    assert p.on_valid_not_improved() is PlanAction.REVERT
    assert p.active is False


def test_keep_resets_the_rollback_streak():
    p = ExplorePlan(enabled=True, budget=1, stop_after_rollbacks=2)
    _rollback_once(p, 1)
    _rollback_once(p, 1)
    assert p.exhausted
    p.on_improved()                       # progress -> basin worth exploring again
    assert not p.exhausted
    assert p.on_valid_not_improved() is PlanAction.HOLD   # opens a plan again


def test_stop_after_rollbacks_zero_disables_guard():
    p = ExplorePlan(enabled=True, budget=1, stop_after_rollbacks=0)
    for _ in range(6):
        _rollback_once(p, 1)
    assert not p.exhausted                # guard off -> never exhausted
    assert p.on_valid_not_improved() is PlanAction.HOLD


def test_needs_best_restore_when_explore_ends_on_held_state():
    # HEAD is a held (non-best) commit at exit -> must restore to the kept-best commit.
    assert needs_best_restore(True, head_commit="held31", last_kept_commit="best17") is True


def test_no_restore_when_head_is_already_best():
    assert needs_best_restore(True, head_commit="best17", last_kept_commit="best17") is False


def test_no_restore_in_greedy_mode():
    # greedy keeps HEAD == best via revert -> never restores (would be a no-op anyway)
    assert needs_best_restore(False, head_commit="x", last_kept_commit="y") is False


def test_no_restore_without_a_kept_commit():
    assert needs_best_restore(True, head_commit="x", last_kept_commit=None) is False
    assert needs_best_restore(True, head_commit=None, last_kept_commit="y") is False


def test_hold_directive_handles_missing_timings():
    d = hold_directive(1, 3, None, None)
    assert "n/a" in d and "step 1/3" in d           # no crash on missing wall_ms/best
