# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/daily_checks.py: the weight comparison, the eval after the last step, and the last steps' reward and KL."""

import json
from pathlib import Path

import pytest
from rl_e2e.gates import daily_checks

ASKED = "CMD: python3 train_async.py --check-weight-update-equal\n"
COMPARED = "[2026-12-22 10:00:00 PID{}] [WeightChecker] handle action=compare allow_quant_error=False\n"
ALL_COMPARED = "".join(COMPARED.format(pid) for pid in range(4))


@pytest.mark.parametrize(
    ("log", "passes"),
    [
        (ASKED + ALL_COMPARED, True),
        (ASKED + COMPARED.format(1) * 4, False),  # four lines of one engine say nothing of the other three
        (ASKED + ALL_COMPARED + "AssertionError: check tensor equality failed: model.layers.3.mlp\n", False),
    ],
)
def test_every_engine_compared_its_weights_and_found_none_unequal(log, passes):
    assert daily_checks.weight_update_equal(log, engines=4)["pass"] is passes


def scores(path: Path, right: int, *, problems: int = 100, rollout: int = 24) -> Path:
    rows = ({"rollout_id": rollout, "dataset": "math500", "index": i, "reward": int(i < right), "truncated": False}
            for i in range(problems))  # fmt: skip
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.mark.parametrize(
    ("on", "state", "passes"),
    [
        ({"right": 86}, "WITHIN_TOLERANCE", True),
        ({"right": 70}, "WORSE", False),
        ({"right": 90, "rollout": 11}, "NOT_RUN", False),  # not the eval after the last step
        ({"right": 90, "problems": 99}, "NOT_RUN", False),
    ],
)
def test_the_final_eval_fails_a_loss_beyond_the_tolerance_and_an_eval_that_is_not_whole(
    tmp_path, on, state, passes
):
    files = {"off": scores(tmp_path / "off", 90), "on": scores(tmp_path / "on", **on)}
    result = daily_checks.final_eval(files, steps=25, delta=0.05, expect_problems=100)
    assert (result["state"], result["pass"]) == (state, passes)


STEADY = [0.3 + (0.02 if i % 2 else -0.02) for i in range(25)]
NOISY = [0.3 + (0.2 if i % 2 else -0.2) for i in range(25)]


@pytest.mark.parametrize(
    ("off", "on", "kl_on", "failed"),
    [
        (STEADY, [r - 0.03 for r in STEADY], 0.0011, []),
        (STEADY, [r - 0.10 for r in STEADY], 0.0009, ["reward"]),
        (NOISY, [r - 0.08 for r in NOISY], 0.0009, []),  # the tolerance widens to two standard errors
        (STEADY, STEADY[:24], 0.0009, ["reward"]),  # the last step is missing
        (STEADY, STEADY, 0.0030, ["kl_loss"]),
    ],
)
def test_the_last_steps_hold_their_reward_and_kl(off, on, kl_on, failed):
    runs = {arm: {"per_step": [{"step": i, "raw_reward": r, "kl_loss": kl} for i, r in enumerate(rewards)]}
            for arm, rewards, kl in (("off", off, 0.0009), ("on", on, kl_on))}  # fmt: skip
    found = daily_checks.tail_window(runs, steps=25, window=10, reward_delta=0.05, kl_loss_ratio=1.5)[
        "failed"
    ]
    assert [name for name in found if name in ("reward", "kl_loss")] == failed
