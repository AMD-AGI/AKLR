# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/pair_verdict.py on made-up pairs: one case for each way a pair fails."""

import json

import pytest
from rl_e2e.gates import pair_verdict

NAN = float("nan")
READY = {"rollout_s": 0.002, "queue_size": 3}  # the step waited for no rollout
FASTER = {"step_time_s": 90.0, "rollout_s": 25.0}


def arm(steps: int = 12, each=lambda n: {}, **every) -> list[dict]:
    """A run's steps: `every` overrides a field on all of them, `each(n)` on step n."""
    row = {"step_time_s": 95.0, "rollout_s": 30.0, "actor_s": 47.0, "ref_logprob_s": 11.0, "weight_sync_s": 3.8,
           "abs_diff": 0.0068, "train_rollout_kl": 0.00024, "grad_norm": 0.07, "raw_reward": 0.06, "queue_size": 0,
           "mean_response_len": 8000.0, "num_training_samples": 128, "truncated_ratio": 0.93}  # fmt: skip
    return [{"step": n, **row, **every, **each(n)} for n in range(steps)]


def aklr_lines(epochs: int = 13) -> list[str]:
    hooks = [f"(CommandActor pid={e}) aklr hooks 8 sglang functions on sglang 1.0.1" for e in range(4)]
    return [*hooks, "[aklr plugin] pid=20 framework=sglang target=x.forward route=gdn result=fallback reason=x",
            *(f"(CommandActor pid={e}) aklr weight epoch {n} (end_weight_update): 0 callbacks, weight_loader on 7 of 9 parameters"
              for n in range(1, epochs + 1) for e in range(4))]  # fmt: skip


@pytest.fixture
def judge(tmp_path):
    def call(
        off: list[dict], on: list[dict], *flags: str, off_log=(), on_log=None, off_hbm=None, on_hbm=None
    ) -> dict:
        ready = [f"(CommandActor pid={e}) [2026-01-01 00:02:00] INFO: Uvicorn running on http://10.0.0.1:2000{e}" for e in range(4)]  # fmt: skip
        logs = {"off": off_log, "on": aklr_lines() if on_log is None else on_log}
        for name, rows, hbm in (("off", off, off_hbm), ("on", on, on_hbm)):
            memory = {} if hbm is None else {"rollout_p95_hbm_gib": hbm, "rollout_peak_hbm_gib": hbm}
            run = {"config": {}, "train_metrics": memory, "health_metrics": {}, "per_step": rows}
            (tmp_path / f"{name}.json").write_text(json.dumps(run))
            (tmp_path / f"aklr_{name}.log").write_text("\n".join([*ready, *logs[name]]) + "\n")
        argv = ["--logs", str(tmp_path), "--out", str(tmp_path), "--off-id", "off", "--on-id", "on", "--steps", "12",
                "--expect-weight-epochs", "13", *flags]  # fmt: skip
        return pair_verdict.verdict(pair_verdict.build_parser().parse_args(argv))

    return call


def test_two_equal_arms_pass(judge):
    result = judge(arm(), arm())
    assert (result["state"], result["regime"], result["failed_checks"]) == ("PASS", "rollout_bound", [])


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"on": arm(13)}, "1_both_runs_finished"),
        ({"on_log": aklr_lines()[4:]}, "2_aklr_hooked_and_traced"),
        ({"off_log": aklr_lines()[:1]}, "2_aklr_hooked_and_traced"),
        ({"on_log": aklr_lines()[:-1]}, "3_weight_epochs_and_no_traceback"),  # one engine is an epoch short
        ({"off_log": ["Traceback (most recent call last):"]}, "3_weight_epochs_and_no_traceback"),
        ({"on": arm(step_time_s=98.5)}, "6_e2e_no_regression"),
        ({"off_hbm": 200.0, "on_hbm": 204.1}, "7_rollout_peak_hbm"),
    ],
    ids=[
        "a step too many",
        "no hooks",
        "the off arm hooked",
        "an epoch lost",
        "a traceback",
        "slower",
        "more memory",
    ],
)
def test_each_way_a_pair_fails(judge, change, failed):
    assert judge(**{"off": arm(), "on": arm()} | change)["failed_checks"] == [failed]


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
    screen = judge(arm(**{name: off}), arm(**{name: on}))["checks"]["4_convergence_risk_screen"]
    assert (screen["metrics"][name]["status"], screen["pass"]) == (status, status != "FAIL")


def test_a_kl_that_rises_and_a_gradient_that_spikes_once_fail_though_their_means_are_fine(judge):
    rising = arm(each=lambda n: {"train_rollout_kl": 0.00015 if n >= 7 else 0.0001})
    spike = arm(each=lambda n: {"grad_norm": 10.0} if n == 1 else {})
    assert judge(arm(), rising)["checks"]["4_convergence_risk_screen"]["failed"] == ["train_rollout_kl"]
    assert judge(arm(), spike)["checks"]["4_convergence_risk_screen"]["failed"] == ["grad_norm"]


def test_steps_trained_on_the_cold_starts_backlog_are_not_steady(judge):
    result = judge(arm(each=lambda n: READY if 1 <= n <= 8 else {}), arm())
    assert (result["state"], result["pass"]) == ("INSUFFICIENT_STEADY_STEPS", False)
    assert result["checks"]["5_steady_state"]["common_legal_steady_steps"] == [9, 10, 11]


@pytest.mark.parametrize(
    ("on", "outcome", "state"),
    [
        (FASTER, "pass", "GAIN_CONFIRMED"),
        ({}, "pass", "NOT_CONFIRMED"),  # the sweep alone is not enough: the pair must show it too
        (FASTER, "inconclusive", "NOT_CONFIRMED"),
        (FASTER, "regression", "REGRESSION"),
    ],
)
def test_the_rollout_gain_is_the_sweeps_and_only_its_regression_fails(judge, tmp_path, on, outcome, state):
    (tmp_path / "sweep.json").write_text(json.dumps({"outcome": outcome}))
    result = judge(arm(), arm(**on), "--sweep-verdict", str(tmp_path / "sweep.json"))
    assert result["checks"]["8_rollout_net_gain"]["state"] == state
    assert result["failed_checks"] == (["8_rollout_net_gain"] if state == "REGRESSION" else [])
