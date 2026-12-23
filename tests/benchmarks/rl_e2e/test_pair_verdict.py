# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/pair_verdict.py on made-up pairs held to the committed recipe: one case for each way a pair fails. How a
mechanism fails in an engine's log is in test_engine_log.py."""

import json
from pathlib import Path

import pytest
from rl_e2e import plan
from rl_e2e.gates import miles_log, pair_verdict

from tests.benchmarks.rl_e2e import engine_lines

NAN = float("nan")
RECIPE = plan.load_config()["models"]["qwen35-35b-a3b"]["daily"]["e2e"]
STEPS = RECIPE["steps"]
READY = {"rollout_s": 0.002, "queue_size": 3}  # the step waited for no rollout
OFF, ON = "\n".join(engine_lines.OFF), "\n".join(engine_lines.on(STEPS + 1))
EVAL = "[2026-12-22 10:00:00.1 rollout_executor] metrics.py:58 - eval 9: {'eval/d': 0.9}"


def steps(ran: int = STEPS, each=lambda n: {}, **every) -> list[dict]:
    """A run's steps: `every` overrides a field on all of them, `each(n)` on step n."""
    row = {
        **dict.fromkeys(miles_log.STEP_FIELDS, 1.0),
        "step_time_s": 95.0,
        "rollout_s": 30.0,
        "abs_diff": 0.0068,
        "train_rollout_kl": 0.00024,
        "grad_norm": 0.07,
        "raw_reward": 0.3,
        "mean_response_len": 8000.0,
        "num_training_samples": 128,
        "queue_size": 0,
    }
    return [{"step": n, **row, **every, **each(n)} for n in range(ran)]


@pytest.fixture
def judge(tmp_path):
    """The verdict on a pair of equal arms, but for the AKLR-off arm's steps and what `on` overrides of the other."""
    scores = tmp_path / "scores.jsonl"
    rows = ({"rollout_id": STEPS - 1, "dataset": "d", "index": i, "reward": i < 90} for i in range(100))
    scores.write_text("".join(json.dumps(row) + "\n" for row in rows))
    arm = {"rc": 0, "steps": steps(), "memory_gib": 200.0, "scores_file": scores}

    def call(off: list[dict] = arm["steps"], **on) -> dict:
        arms = {"off": arm | {"log": OFF, "steps": off}, "on": arm | {"log": ON} | on}
        return pair_verdict.judge(arms, RECIPE, eval_problems=100)

    return call


def test_two_equal_arms_pass(judge):
    result = judge()
    assert (result["state"], result["failed_checks"]) == ("PASS", [])
    assert result["steady"]["steps"] == list(range(RECIPE["skip_first"], STEPS))
    assert result["steady"]["on"]["tok_per_gpu_s"] == round(128 * 8000 / (95.0 * 8), 1)


@pytest.mark.parametrize(
    ("failed", "on"),
    [
        ("runs_finished", {"rc": 1}),
        ("runs_finished", {"steps": steps(STEPS + 1)}),
        ("weight_epochs", {"log": ON + "\nCUDA out of memory"}),
        ("e2e_no_regression", {"steps": steps(step_time_s=98.5)}),
        ("rollout_memory", {"memory_gib": 204.1}),
        ("rollout_memory", {"memory_gib": None}),
        ("final_eval", {"scores_file": Path("none")}),
        ("tail_window", {"steps": steps(raw_reward=0.2)}),
    ],
)
def test_each_way_a_pair_fails(judge, failed, on):
    assert judge(**on)["failed_checks"] == [failed]


@pytest.mark.parametrize(
    ("name", "off", "on", "status"),
    [
        ("abs_diff", 0.0078, 0.0081, "FAIL"),  # the red line
        ("abs_diff", 0.0050, 0.0061, "FAIL"),  # the margin over the off arm
        ("train_rollout_kl", 0.00030, 0.00031, "FAIL"),
        ("train_rollout_kl", 0.00020, 0.00026, "FAIL"),
        ("train_rollout_kl", 0.00024, NAN, "FAIL"),
        ("mean_response_len", 8000.0, 6700.0, "FAIL"),
        ("grad_norm", 0.07, 0.0, "FAIL"),
        ("grad_norm", 0.07, NAN, "FAIL"),
        ("raw_reward", 0.06, 0.029, "ALARM"),  # shown, and fails nothing
    ],
)
def test_the_screen_holds_each_metric_to_its_bounds(judge, name, off, on, status):
    screen = judge(steps(**{name: off}), steps=steps(**{name: on}))["checks"]["convergence_screen"]
    assert (screen["metrics"][name]["status"], screen["pass"]) == (status, status != "FAIL")


@pytest.mark.parametrize(
    ("metric", "value"),
    [
        ("train_rollout_kl", lambda n: 0.00015 if n >= 7 else 0.0001),  # it rises
        ("grad_norm", lambda n: 10.0 if n == 1 else 0.07),  # a spike before the window
    ],
)
def test_a_metric_whose_mean_is_fine_fails_on_its_course(judge, metric, value):
    metrics = judge(steps=steps(each=lambda n: {metric: value(n)}))["checks"]["convergence_screen"]["metrics"]
    assert [name for name, found in metrics.items() if found["status"] == "FAIL"] == [metric]


@pytest.mark.parametrize(
    ("each", "full", "steady"),
    [
        (lambda n: READY if 1 <= n <= 10 else {}, 0, range(11, STEPS)),  # the cold start's backlog
        (lambda n: READY if n == 10 else {}, 0, range(4, STEPS)),  # ready after the engines were waited for
        (lambda n: {"rollout_s": 0.002}, 16, range(4, STEPS)),  # the engines out-produce the trainer
        (lambda n: {"rollout_s": None}, 0, ()),  # nothing says which steps waited
    ],
)
def test_which_steps_are_steady(judge, each, full, steady):
    result = judge(steps(queue_size=full, each=each))
    assert result["steady"]["steps"] == list(steady)
    is_comparable = len(steady) >= RECIPE["min_steady_steps"]
    assert result["state"] == ("PASS" if is_comparable else "INSUFFICIENT_STEADY_STEPS")


def test_the_step_after_an_eval_is_not_steady(judge):
    assert 10 not in judge(log=f"{ON}\n{EVAL}")["steady"]["steps"]
