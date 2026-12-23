# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/daily_checks.py: what the daily pair is held to beside its speed."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from rl_e2e.gates import daily_checks

from tests.benchmarks.rl_e2e.g3_runs import arm, judge

CMD = "CMD: python3 train_async.py --check-weight-update-equal --check-weight-update-skip-list visual\n"
COMPARE = "\x1b[36m(CommandActor pid={0})\x1b[0m [2026-12-22 10:00:00 PID{0}] [WeightChecker] handle action=compare allow_quant_error=False\n"
UNEQUAL = "AssertionError: check tensor equality failed: model.layers.3.mlp\n"
COMPARES = "".join(COMPARE.format(pid) for pid in range(4))


@pytest.mark.parametrize(
    ("log", "passes"),
    [
        (CMD + COMPARES, True),
        (COMPARES, False),  # never asked for
        (CMD, False),
        (CMD + COMPARE.format(1) * 4, False),  # four lines of one engine say nothing of the other three
        (CMD + COMPARES + UNEQUAL, False),
    ],
)
def test_every_engine_must_have_compared_its_weights_and_found_none_unequal(log, passes):
    assert daily_checks.weight_update_equal(log, engines=4)["pass"] == passes


def test_an_eval_delays_the_step_after_the_one_it_is_logged_under():
    start = "(E pid=1) [2026-12-21 {}.817 rollout_executor] fully_async_rollout.py:136 - Pausing fully-async producer submissions for shared-engine eval\n"
    end = "(E pid=1) [2026-12-21 {}.249 rollout_executor] metrics.py:58 - eval {}: {{'eval/math500_100': 0.91}}\n"
    log = (
        start.format("08:44:08")
        + end.format("08:45:37", 0)
        + start.format("09:27:01")
        + end.format("09:28:45", 24)
    )
    evals = daily_checks.eval_timing(log)
    assert [(e["rollout_id"], e["wall_s"]) for e in evals] == [(0, 89.0), (24, 104.0)]
    assert daily_checks.delayed_steps(evals, 50) == [1, 25]
    assert daily_checks.delayed_steps(evals, 25) == [1]  # nothing comes after the last step


def scores(
    path: Path, right: int, *, problems: int = 100, rollout_id: int = 24, dataset: str = "math500"
) -> Path:
    rows = [
        {"rollout_id": 0, "dataset": dataset, "index": i, "reward": 0, "truncated": False}
        for i in range(problems)
    ]
    rows += [{"rollout_id": rollout_id, "dataset": dataset, "index": i, "reward": int(i < right), "truncated": False}
             for i in range(problems)]  # fmt: skip
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def final_eval(off: Path | None, on: Path | None) -> dict:
    return daily_checks.final_eval({"off": off, "on": on}, steps=25, delta=0.05, expect_problems=100)


@pytest.mark.parametrize(
    ("off", "on", "state", "passes"),
    [
        (90, 88, "WITHIN_TOLERANCE", True),
        (90, 86, "WITHIN_TOLERANCE", True),  # its interval excludes zero, and the tolerance covers it
        (90, 70, "WORSE", False),
        (70, 90, "BETTER", True),
    ],
)
def test_the_final_eval_fails_only_a_loss_beyond_the_tolerance_and_the_noise(
    tmp_path, off, on, state, passes
):
    result = final_eval(scores(tmp_path / "off", off), scores(tmp_path / "on", on))
    assert (result["state"], result["pass"]) == (state, passes)
    assert result["arms"]["on"]["accuracy"] == on / 100 and result["arms"]["on"]["steps_trained"] == 25


def test_the_final_eval_pairs_the_arms_problem_by_problem(tmp_path):
    paired = final_eval(scores(tmp_path / "off", 90), scores(tmp_path / "on", 88))["paired"]
    counts = {k: paired[k] for k in ("both_right", "on_only", "off_only", "neither")}
    assert counts == {"both_right": 88, "on_only": 0, "off_only": 2, "neither": 10}
    assert (paired["diff"], paired["mcnemar_p"]) == (-0.02, 0.5)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (None, "no eval scores of the AKLR-on arm"),
        ({"rollout_id": 11}, "after 12 steps"),
        ({"problems": 99}, "99 problems"),
        ({"dataset": "other"}, "same problems"),
    ],
)
def test_an_eval_that_is_not_the_whole_one_after_the_last_step_is_not_run(tmp_path, change, why):
    on = tmp_path / "absent" if change is None else scores(tmp_path / "on", 90, **change)
    result = final_eval(scores(tmp_path / "off", 90), on)
    assert (result["state"], result["pass"]) == ("NOT_RUN", False) and why in result["why"]


def test_mcnemar_is_the_exact_binomial_test_of_the_problems_that_differ():
    assert daily_checks.mcnemar_exact(5, 5) == 1.0
    assert daily_checks.mcnemar_exact(0, 5) == pytest.approx(2 * 0.5**5)
    assert (
        daily_checks.mcnemar_exact(1, 9)
        == daily_checks.mcnemar_exact(9, 1)
        == pytest.approx(2 * (1 + 10) / 2**10)
    )


def test_the_bootstrap_interval_is_seeded_and_as_wide_as_the_normal_one():
    diffs = [0.0] * 100 + [-1.0] * 20 + [1.0] * 10
    found = daily_checks.bootstrap_ci(diffs, draws=2000, seed=1)
    assert found == daily_checks.bootstrap_ci(diffs, draws=2000, seed=1)
    sd = math.sqrt(sum((d + 10 / 130) ** 2 for d in diffs) / 130)
    assert found["mean"] == pytest.approx(-10 / 130)
    assert found["hi"] - found["lo"] == pytest.approx(2 * 1.96 * sd / math.sqrt(130), rel=0.15)


def test_an_eval_under_rollout_k_is_after_k_plus_one_steps_but_for_the_one_before_training(tmp_path):
    path = tmp_path / "scores.jsonl"
    evals = ((0, [0, 1]), (0, [1, 1]), (24, [1, None]))
    path.write_text("".join(json.dumps({"rollout_id": rollout, "dataset": "a", "index": i, "reward": reward}) + "\n"
                            for rollout, rewards in evals for i, reward in enumerate(rewards)))  # fmt: skip
    points = daily_checks.read_scores(path)
    assert [(p["steps_trained"], p["correct"], p["no_reward"]) for p in points] == [
        (0, 1, 0),
        (1, 2, 0),
        (25, 1, 1),
    ]


def tail_window(off: list[float], on: list[float], kl_off: float = 9e-4, kl_on: float = 9e-4) -> dict:
    runs = {name: {"per_step": [{"step": i, "raw_reward": r, "kl_loss": kl + (i % 3) * 1e-5} for i, r in enumerate(rewards)]}
            for name, rewards, kl in (("off", off, kl_off), ("on", on, kl_on))}  # fmt: skip
    return daily_checks.tail_window(runs, steps=25, window=10, reward_delta=0.05, kl_loss_ratio=1.5)


STEADY = [0.3 + (0.02 if i % 2 else -0.02) for i in range(25)]
NOISY = [0.3 + (0.2 if i % 2 else -0.2) for i in range(25)]


@pytest.mark.parametrize(
    ("off", "on", "failed"),
    [
        (STEADY, STEADY[::-1], []),
        (STEADY, [r - 0.03 for r in STEADY], []),
        (STEADY, [r - 0.10 for r in STEADY], ["reward"]),
        (NOISY, [r - 0.08 for r in NOISY], []),  # the tolerance widens to two standard errors
        (STEADY, [r + 0.20 for r in STEADY], []),
        (STEADY, STEADY[:24], ["reward"]),  # the last step's reward is missing
    ],
)
def test_the_reward_of_the_last_steps_is_held_to_a_tolerance(off, on, failed):
    result = tail_window(off, on)
    assert (result["failed"], result["pass"]) == (failed, not failed)


@pytest.mark.parametrize(("kl_on", "failed"), [(0.0011, []), (0.0030, ["kl_loss"])])
def test_the_kl_loss_of_the_last_steps_may_not_drift_up(kl_on, failed):
    assert tail_window(STEADY, STEADY, kl_on=kl_on)["failed"] == failed


def test_the_reward_curve_is_of_blocks_of_five_steps():
    curve = tail_window([0.1 * (i // 5) for i in range(25)], STEADY)["curve"]
    assert [point["steps"] for point in curve] == [[0, 4], [5, 9], [10, 14], [15, 19], [20, 24]]
    assert [point["off"] for point in curve] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


def test_g3_holds_a_pair_to_them_when_it_is_told_to(tmp_path):
    flags = ("--eval-scores-off", str(scores(tmp_path / "s_off", 90)), "--eval-scores-on", str(scores(tmp_path / "s_on", 60)),
             "--eval-problems", "100", "--expect-weight-update-equal", "--expect-r3-guard", "--tail-window", "10")  # fmt: skip
    result = judge(tmp_path, arm(25), arm(25, raw_reward=0.0), *flags, steps=25)
    assert result["failed_checks"] == [
        "10_r3_route_guard",
        "11_final_eval",
        "12_tail_window",
        "9_weight_update_equal",
    ]
