# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Gate G3's verdict (gates/g3_verdict.py) and the log parser it reads (profilers/parse_baseline_logs.py), on a real
pair's logs and on made-up runs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from rl_e2e.gates import g3_verdict
from rl_e2e.profilers import parse_baseline_logs as log_parser

from tests.benchmarks.rl_e2e.g3_runs import (
    aklr_on_lines,
    arguments,
    arm,
    backlog_until,
    judge,
    write_pair,
)

ROOT = Path(g3_verdict.__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "g3_pair_20261216"
RUN_IDS = {arm: f"20261216_g3_async_4p4_aklr_{arm}" for arm in ("off", "on")}


def metric(result: dict, name: str) -> dict:
    return result["checks"]["4_convergence_risk_screen"]["metrics"][name]


def sweep_file(tmp_path: Path, outcome: str) -> str:
    path = tmp_path / "sweep_verdict.json"
    path.write_text(json.dumps({"outcome": outcome}))
    return str(path)


# ------------------------------------------------------------------ a real pair, from its logs


@pytest.fixture(scope="module")
def replay(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("g3_pair")
    windows = [json.loads(line) for line in (FIXTURE / "run_windows.jsonl").read_text().splitlines()]
    for (name, run_id), window in zip(RUN_IDS.items(), windows):
        (out / f"g3_aklr_{name}.log").write_text((FIXTURE / f"g3_aklr_{name}.log.txt").read_text())
        subprocess.run(
            [sys.executable, str(ROOT / "profilers" / "parse_baseline_logs.py"), "--log", str(out / f"g3_aklr_{name}.log"),
             "--mem-csv", str(FIXTURE / "mem_monitor.csv.txt"), "--start-epoch", str(window["start_epoch"]),
             "--end-epoch", str(window["end_epoch"]), "--skip-first", "3", "--run-id", run_id,
             "--export-run-json", str(out / f"{run_id}.json")],
            check=True,
        )  # fmt: skip
    return out


@pytest.mark.parametrize("name", ["off", "on"])
def test_the_parser_reads_a_real_log_as_the_run_json_on_record(replay, name):
    parsed, recorded = (json.loads((at / f"{RUN_IDS[name]}.json").read_text()) for at in (replay, FIXTURE))
    for section in ("step_time_breakdown", "health_metrics", "train_metrics"):
        assert recorded[section].items() <= parsed[section].items()
    for now, then in zip(parsed["per_step"], recorded["per_step"], strict=True):
        assert then.items() <= now.items()


def test_a_real_pair_passes_with_the_numbers_it_measured(replay):
    result = g3_verdict.verdict(g3_verdict.build_parser().parse_args(
        ["--logs", str(replay), "--out", str(replay), "--off-id", RUN_IDS["off"], "--on-id", RUN_IDS["on"], "--steps", "12"]
    ))  # fmt: skip
    assert (result["state"], result["regime"]) == ("PASS", "rollout_bound")
    classes = {name: info["classes"] for name, info in result["checks"]["5_steady_state"]["arms"].items()}
    assert [step for step, found in classes["off"].items() if found == "cold_start_backlog"] == [
        "1",
        "2",
        "3",
        "4",
    ]
    assert [step for step, found in classes["on"].items() if found == "cold_start_backlog"] == ["1"]
    steady = result["reported_not_gated"]["common_legal_steady_steps"]
    assert steady["steps"] == list(range(5, 12)) and steady["off"]["e2e_effective_tok_per_gpu_s"] == 1367.5
    assert metric(result, "train_rollout_kl")["on"] == pytest.approx(0.000238, abs=5e-7)
    assert result["health"] == {
        "engine_startup_s": {"off": 133.2, "on": 227.9},
        "engines_ready": {"off": 4, "on": 4},
        "freeze_gc_failed_count": {"off": 0, "on": 3},
    }
    # the traceback of a warning SGLang carries on from is no failure
    assert result["checks"]["3_weight_epochs_and_no_traceback"]["tolerated_warnings"]["on"] == {
        "post-warmup freeze_gc failed": 3
    }


def test_a_step_whose_record_holds_a_nan_lacks_its_metrics(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("x log_utils.py:1 - step 0: {'train/grad_norm': 0.5}\nx log_utils.py:1 - step 1: {'train/grad_norm': nan}\n"
                   "x perf.py:1 - perf 1: {'perf/step_time': 9.0}\n")  # fmt: skip
    rows = [log_parser.step_row(record) for record in log_parser.parse_miles_log(log)]
    assert [(r["grad_norm"], r["step_time_s"]) for r in rows] == [(0.5, None), (None, 9.0)]


def test_memory_is_the_highest_rollout_card_inside_the_arms_window(tmp_path):
    rows = [["epoch", *(f"gpu{i}_vram_gib" for i in range(8))]]
    rows += [[epoch, 9, 9, 9, 9, used, 1, 1, 1] for epoch, used in ((10, 99), (20, 5), (30, 7), (40, 99))]
    text = "\n".join(",".join(map(str, row)) for row in rows)
    (tmp_path / "mem.csv").write_text(text + "\n25,9,9")  # the monitor was still writing
    assert log_parser.read_memory(tmp_path / "mem.csv", 15, 35) == {
        "train_peak_hbm_gib": 9, "rollout_peak_hbm_gib": 7, "rollout_p95_hbm_gib": 7
    }  # fmt: skip


# ------------------------------------------------------------------ steady state


IDLE, FULL, WAITED = (
    {"rollout_s": 0.2, "queue_size": 3},
    {"rollout_s": 0.2, "queue_size": 16},
    {"queue_size": 0},
)
B, R, T, S = "cold_start_backlog", "rollout_bound", "train_bound", "steady_batch_ready"


@pytest.mark.parametrize(
    ("steps", "classes"),
    [
        pytest.param([IDLE, IDLE, IDLE, WAITED, WAITED], [B, B, B, R, R], id="a backlog before the first wait"),
        pytest.param([WAITED, WAITED, IDLE, FULL, WAITED], [R, R, S, S, R], id="a batch ready after a wait"),
        pytest.param([FULL] * 5, [T] * 5, id="the buffer full throughout"),
        pytest.param([FULL, FULL, FULL, FULL, WAITED], [B, B, B, B, R], id="full for two steps of the window only"),
        pytest.param([FULL, FULL, FULL, FULL, FULL, WAITED], [T] * 5 + [R], id="full, then a wait"),
        pytest.param(
            [FULL, FULL, FULL, {"rollout_s": 0.2, "queue_size": None}, FULL], [B] * 5, id="a depth not logged ends the run"
        ),
        pytest.param([WAITED, WAITED, {"rollout_s": None}], ["NOT_LOGGED"] * 3, id="a wait not logged"),
    ],
)  # fmt: skip
def test_the_class_of_a_step_follows_from_the_wait_and_the_buffer(steps, classes):
    found = g3_verdict.classify_arm(arm(len(steps) + 1, each=lambda n: steps[n - 1] if n else None), skip=3)
    assert list(found["classes"].values()) == ["cold_start", *classes]
    legal = [n for n, name in enumerate(classes, start=1) if n >= 3 and name in (R, T, S)]
    assert found["legal_steady_steps"] == legal


@pytest.mark.parametrize(
    ("off", "on", "regime"),
    [
        ({}, {}, "rollout_bound"),
        (FULL, FULL, "train_bound"),
        ({}, FULL, "mixed"),
    ],
)
def test_the_regime_is_train_bound_only_when_both_arms_are(tmp_path, off, on, regime):
    result = judge(tmp_path, arm(each=lambda n: off if n else None), arm(each=lambda n: on if n else None))
    assert (result["state"], result["regime"]) == ("PASS", regime)


def test_a_step_an_eval_delayed_is_not_steady_in_either_arm(tmp_path):
    held = ["(E pid=1) [2026-01-01 00:09:00.817 x] f.py:1 - Pausing fully-async producer submissions for shared-engine eval",
            "(E pid=1) [2026-01-01 00:10:30.249 x] metrics.py:58 - eval 6: {'eval/math500_100': 0.91}"]  # fmt: skip
    result = judge(tmp_path, arm(), arm(), off_log=held)
    assert result["checks"]["5_steady_state"]["common_legal_steady_steps"] == [3, 4, 5, 6, 8, 9, 10, 11]


def test_too_few_common_steady_steps_are_not_a_pass_and_the_command_exits_with_4(tmp_path):
    write_pair(tmp_path, backlog_until(8, 12), arm())
    command = [sys.executable, str(ROOT / "gates" / "g3_verdict.py"), *arguments(tmp_path, steps=12)]
    assert subprocess.run(command, capture_output=True).returncode == 4
    written = json.loads((tmp_path / "g3" / "g3_e2e_ab.json").read_text())
    assert (written["state"], written["pass"], written["failed_checks"]) == (
        "INSUFFICIENT_STEADY_STEPS",
        False,
        [],
    )
    assert subprocess.run([*command, "--min-steady-steps", "3"], capture_output=True).returncode == 0
    assert subprocess.run([*command, "--rc-on", "1"], capture_output=True).returncode == 1


# ------------------------------------------------------------------ the runs, the engines, the weight epochs


@pytest.mark.parametrize(
    ("steps_on", "flags"), [(12, ("--rc-on", "1")), (12, ("--parse-rc-off", "1")), (10, ()), (13, ())]
)
def test_an_arm_that_did_not_run_as_asked_fails(tmp_path, steps_on, flags):
    assert "1_both_runs_finished" in judge(tmp_path, arm(), arm(steps_on), *flags)["failed_checks"]


def test_an_arm_without_a_run_json_fails(tmp_path):
    write_pair(tmp_path, arm(), arm())
    (tmp_path / "g3" / "on.json").unlink()
    result = g3_verdict.verdict(g3_verdict.build_parser().parse_args(arguments(tmp_path, steps=12)))
    assert result["state"] == "FAIL" and "1_both_runs_finished" in result["failed_checks"]


HOOKED = aklr_on_lines(13)


@pytest.mark.parametrize(
    ("logs", "failed"),
    [
        ({"on_log": [line for line in HOOKED if "aklr hooks" not in line]}, "2_aklr_hooked_and_traced"),
        ({"on_log": [line for line in HOOKED if "[aklr plugin]" not in line]}, "2_aklr_hooked_and_traced"),
        ({"off_log": HOOKED[:1]}, "2_aklr_hooked_and_traced"),
        ({"on_log": HOOKED[:-1]}, "3_weight_epochs_and_no_traceback"),
        ({"on_log": aklr_on_lines(12)}, "3_weight_epochs_and_no_traceback"),
        ({"off_log": ["Traceback (most recent call last):"]}, "3_weight_epochs_and_no_traceback"),
    ],
    ids=["no hook", "no trace", "the off arm hooked", "an engine short of an epoch", "the last epoch missing", "a traceback"],
)  # fmt: skip
def test_what_the_logs_must_show(tmp_path, logs, failed):
    result = judge(tmp_path, arm(), arm(), "--expect-weight-epochs", "13", **logs)
    assert result["failed_checks"] == [failed]


# ------------------------------------------------------------------ the convergence-risk screen


NAN = float("nan")


@pytest.mark.parametrize(
    ("name", "off", "on", "status"),
    [
        ("abs_diff", 0.0075, 0.0080, "PASS"),
        ("abs_diff", 0.0078, 0.0081, "FAIL"),  # the red line
        ("abs_diff", 0.0050, 0.0061, "FAIL"),  # the margin over the off arm
        ("abs_diff", 0.0068, None, "FAIL"),
        ("train_rollout_kl", 0.00024, 0.00030, "PASS"),
        ("train_rollout_kl", 0.00030, 0.00031, "FAIL"),  # the red line
        ("train_rollout_kl", 0.00020, 0.00026, "FAIL"),  # the ratio to the off arm
        ("train_rollout_kl", 0.00024, NAN, "FAIL"),
        ("mean_response_len", 8000.0, 6900.0, "PASS"),
        ("mean_response_len", 8000.0, 6700.0, "FAIL"),
        ("mean_response_len", 8000.0, 9300.0, "FAIL"),
        ("grad_norm", 0.07, 0.0, "FAIL"),
        ("grad_norm", 0.0, 0.07, "FAIL"),  # no reference to hold a spike to
        ("grad_norm", NAN, 0.07, "FAIL"),
        ("raw_reward", 0.06, 0.029, "ALARM"),
        ("raw_reward", 0.06, 0.031, "PASS"),
    ],
)
def test_the_screen_holds_each_metric_to_its_bounds(tmp_path, name, off, on, status):
    result = judge(tmp_path, arm(**{name: off}), arm(**{name: on}))
    assert metric(result, name)["status"] == status
    assert result["checks"]["4_convergence_risk_screen"]["pass"] == (status != "FAIL")


@pytest.mark.parametrize(
    ("step", "value", "failed"), [(1, 10.0, ["no_spike"]), (0, NAN, ["finite"]), (7, None, ["finite"])]
)
def test_the_gradient_is_checked_on_every_step_those_before_the_window_too(tmp_path, step, value, failed):
    result = judge(tmp_path, arm(), arm(each=lambda n: {"grad_norm": value} if n == step else None))
    assert metric(result, "grad_norm")["failed"] == failed


@pytest.mark.parametrize("skip", ["3", "5"])
@pytest.mark.parametrize(
    ("rises_at", "failed"), [(7, ["second_half_over_first_half"]), (12, ["later_steps_over_first_half"])]
)
def test_a_kl_that_rises_over_the_run_fails_though_its_mean_is_fine(tmp_path, skip, rises_at, failed):
    drifting = arm(
        18, each=lambda n: {"train_rollout_kl": 0.00015 if rises_at <= n < rises_at + 6 else 0.0001}
    )
    result = judge(tmp_path, arm(18), drifting, "--skip-first", skip, steps=18)
    assert metric(result, "train_rollout_kl")["failed"] == failed


# ------------------------------------------------------------------ throughput, memory, rollout gain


@pytest.mark.parametrize(("step_time", "failed"), [(97.5, []), (98.5, ["6_e2e_no_regression"])])
def test_e2e_throughput_may_not_fall_three_percent_below_the_off_arm(tmp_path, step_time, failed):
    assert judge(tmp_path, arm(), arm(step_time_s=step_time))["failed_checks"] == failed


def test_shorter_responses_are_not_a_faster_run(tmp_path):
    shorter = arm(each=lambda n: {"mean_response_len": 7200.0, "step_time_s": 90.0} if n else None)
    e2e = judge(tmp_path, arm(), shorter)["checks"]["6_e2e_no_regression"]
    assert not e2e["pass"] and e2e["delta_pct"] == pytest.approx((0.9 * 95 / 90 - 1) * 100, abs=0.01)


def hbm(p95: float, peak: float) -> dict:
    return {"rollout_p95_hbm_gib": p95, "rollout_peak_hbm_gib": peak}


@pytest.mark.parametrize(
    ("off", "on", "stat", "status"),
    [
        (hbm(200, 210), hbm(204, 230), "p95", "PASS"),
        (hbm(200, 210), hbm(204, 230), "peak", "FAIL"),
        (hbm(200, 210), hbm(204.1, 210), "p95", "FAIL"),
        ({}, hbm(200, 210), "p95", "FAIL"),  # nothing to compare with
        ({}, {}, "p95", "NO_MEM_DATA"),
    ],
)
def test_rollout_memory_may_not_grow_four_gib_over_the_off_arm(tmp_path, off, on, stat, status):
    result = judge(tmp_path, arm(), arm(), "--hbm-stat", stat, off_metrics=off, on_metrics=on)
    check = result["checks"]["7_rollout_peak_hbm"]
    assert (check["status"], check["pass"]) == (status, status != "FAIL")


FASTER = {"step_time_s": 90.0, "rollout_s": 25.0}


@pytest.mark.parametrize(
    ("off", "on", "outcome", "state"),
    [
        ({}, FASTER, "pass", "GAIN_CONFIRMED"),
        ({}, {}, "pass", "NOT_CONFIRMED"),  # ruler A alone is not enough: the pair must show it too
        ({}, FASTER | {"rollout_s": 31.0}, "pass", "NOT_CONFIRMED"),
        ({}, FASTER, "inconclusive", "NOT_CONFIRMED"),
        (FULL, FULL, "pass", "GAIN_CONFIRMED"),  # train_bound: the step time cannot show it
        ({}, FASTER, "regression", "REGRESSION"),
        (FULL, FULL, "regression", "REGRESSION"),
        ({}, FASTER, None, "NOT_JUDGED"),
    ],
)
def test_the_rollout_gain_is_judged_by_ruler_a_and_only_its_regression_fails(
    tmp_path, off, on, outcome, state
):
    flags = ("--sweep-verdict", sweep_file(tmp_path, outcome)) if outcome else ()
    result = judge(
        tmp_path, arm(each=lambda n: off if n else None), arm(each=lambda n: on if n else None), *flags
    )
    assert result["checks"]["8_rollout_net_gain"]["state"] == state
    assert result["failed_checks"] == (["8_rollout_net_gain"] if state == "REGRESSION" else [])


def test_a_sweep_that_is_no_measurement_is_refused_as_a_ruler(tmp_path):
    with pytest.raises(ValueError, match="'invalid'"):
        judge(tmp_path, arm(), arm(), "--sweep-verdict", sweep_file(tmp_path, "invalid"))
