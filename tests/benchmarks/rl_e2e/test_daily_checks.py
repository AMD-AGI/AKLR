# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/daily_checks.py: the eval after the last step, and the last steps' reward and KL."""

import json
from pathlib import Path

import pytest
from rl_e2e.gates import daily_checks


def scores(path: Path, right: int, *, problems=100, rollout=24, first=0, cut=0) -> Path:
    """A score file of the eval before training, all right, and of the one logged under `rollout`."""
    rewards = {0: [1] * problems, rollout: [int(i < right) for i in range(problems)]}
    rows = [
        {"rollout_id": logged, "dataset": "d", "index": i, "reward": reward}
        for logged, found in rewards.items()
        for i, reward in enumerate(found, first)
    ]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    path.write_text(text[: len(text) - cut])
    return path


@pytest.mark.parametrize(
    ("on", "passes", "said"),
    [
        ({"right": 86}, True, "AKLR on 86/100 against off 90/100"),
        ({"right": 70}, False, "AKLR on 70/100 against off 90/100"),
        ({"right": 90, "rollout": 11}, False, "100 after step 12"),  # not the eval after the last step
        ({"right": 90, "problems": 99}, False, "99 after step 25"),
        ({"right": 90, "cut": 5}, False, "99 after step 25"),  # killed as it wrote its last score
        ({"right": 90, "first": 1}, False, "not scored on the same problems"),
    ],
)
def test_the_final_eval_fails_a_loss_beyond_the_tolerance_and_an_eval_that_is_not_whole(
    tmp_path, on, passes, said
):
    files = {"off": scores(tmp_path / "off", 90), "on": scores(tmp_path / "on", **on)}
    result = daily_checks.final_eval(files, steps=25, delta=0.05, problems=100)
    assert result["pass"] is passes and said in result["why"]


STEADY = [0.3 + (0.02 if i % 2 else -0.02) for i in range(25)]
NOISY = [0.3 + (0.2 if i % 2 else -0.2) for i in range(25)]


@pytest.mark.parametrize(
    ("off", "on", "kl_on", "failed"),
    [
        (STEADY, [r - 0.03 for r in STEADY], 0.0011, []),
        (STEADY, [r - 0.10 for r in STEADY], 0.0009, ["reward"]),
        (NOISY, [r - 0.08 for r in NOISY], 0.0009, []),  # the tolerance widens to two standard errors
        (STEADY, [*STEADY[:24], None], 0.0009, ["reward"]),  # the last step lacks it
        (STEADY, STEADY, 0.0030, ["kl_loss"]),
    ],
)
def test_the_last_steps_hold_their_reward_and_kl(off, on, kl_on, failed):
    steps = {
        arm: [{"step": i, "raw_reward": reward, "kl_loss": kl} for i, reward in enumerate(rewards)]
        for arm, rewards, kl in (("off", off, 0.0009), ("on", on, kl_on))
    }
    result = daily_checks.tail_window(steps, 25, {"steps": 10, "reward_delta": 0.05, "kl_loss_ratio": 1.5})
    assert [name for name, metric in result["metrics"].items() if metric["status"] != "PASS"] == failed
    assert result["pass"] is (not failed)
