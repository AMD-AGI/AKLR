# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Gate G3's verdict (gates/g3_verdict.py) and the Fully-Async log parser (profilers/parse_baseline_logs.py) on a
CPU: the logs of the G3 pair of 2026-12-16 replayed from tests/benchmarks/rl_e2e/fixtures/g3_pair_20261216/ (the lines the parsers read, cut from the two
arms' logs by trim_log.py there), and runs made up for what that job did not show: a train_bound steady state, a
cold-start backlog that outlasts the one top-up, a drifting KL, a gradient spike, an entropy collapse, a response
length that drifts, a reward collapse, and each branch of the rollout-gain degrade.

    python3 -m pytest tests/benchmarks/rl_e2e/test_g3_verdict.py -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from rl_e2e.gates import g3_verdict
from rl_e2e.profilers import parse_baseline_logs as log_parser

from tests.benchmarks.rl_e2e.g3_runs import (
    FIXTURE,
    OFF_ID,
    OLD_VERDICT,
    ON_ID,
    ROOT,
    SERIES,
    aklr_on_lines,
    arm,
    backlog_until,
    draining,
    engine_lines,
    instrumented,
    judge,
    kl_bump,
    kl_step_up,
    never_waits_full,
    replay_verdict,
    run_json,
    screen,
    sweep_raw,
    sweep_verdict,
    write_sweep_verdict,
)

# ------------------------------------------------------------------ the G3 pair of 2026-12-16, replayed


@pytest.fixture(scope="module")
def replay(tmp_path_factory) -> Path:
    """The two arms of the G3 pair of 2026-12-16 parsed again from the fixture logs, as the job itself parses them."""
    out = tmp_path_factory.mktemp("g3_pair_20261216")
    (out / "logs").mkdir()
    windows = {
        r["run_name"]: r for r in map(json.loads, (FIXTURE / "run_windows.jsonl").read_text().splitlines())
    }
    for name, run_id in (("g3_aklr_off", OFF_ID), ("g3_aklr_on", ON_ID)):
        # the fixture is kept as .log.txt (and .csv.txt): the repository ignores *.log and *.csv
        log = out / "logs" / f"{name}.log"
        log.write_text((FIXTURE / f"{name}.log.txt").read_text())
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "profilers" / "parse_baseline_logs.py"),
                "--log",
                str(log),
                "--mem-csv",
                str(FIXTURE / "mem_monitor.csv.txt"),
                "--start-epoch",
                str(windows[name]["start_epoch"]),
                "--end-epoch",
                str(windows[name]["end_epoch"]),
                "--skip-first",
                "3",
                "--mode",
                "async",
                "--phase",
                "p1a_g3",
                "--no-shuffle",
                "--run-id",
                run_id,
                "--export-run-json",
                str(out / f"{run_id}.json"),
                *(["--aklr-enabled"] if name.endswith("on") else []),
            ],
            check=True,
            capture_output=True,
        )
    return out


def test_the_parser_reads_the_g3_pair_of_20261216_as_the_run_jsons_on_record(replay):
    for run_id in (OFF_ID, ON_ID):
        parsed = json.loads((replay / f"{run_id}.json").read_text())
        recorded = json.loads((FIXTURE / f"{run_id}.json").read_text())
        for section in ("step_time_breakdown", "health_metrics", "train_metrics"):
            for key, value in recorded[section].items():
                assert parsed[section][key] == value, (run_id, section, key)
        for now, then in zip(parsed["per_step"], recorded["per_step"], strict=True):
            assert {k: now[k] for k in then} == then


def test_the_g3_pair_of_20261216_keeps_what_it_measured(replay):
    result = replay_verdict(replay)
    steady = result["reported_not_gated"]["common_legal_steady_steps"]
    # the steps neither arm trained on a backlog, and the step time of each arm on them
    assert steady["steps"] == [5, 6, 7, 8, 9, 10, 11]
    assert steady["off"]["global_step_time_mean_s"] == pytest.approx(93.79, abs=0.005)
    assert steady["on"]["global_step_time_mean_s"] == pytest.approx(95.72, abs=0.005)
    assert steady["off"]["e2e_effective_tok_per_gpu_s"] == 1367.5  # the whitelist baseline on record
    arms = result["checks"]["5_steady_state"]["arms"]
    assert arms["off"]["backlog_steps"] == [1, 2, 3, 4] and arms["on"]["backlog_steps"] == [1]
    assert result["regime"] == "rollout_bound"
    # the numerics over the gate window (steps 3-11), as the p1a report gives them
    assert screen(result, "abs_diff")["on"] == pytest.approx(0.00677, abs=5e-6)
    assert screen(result, "abs_diff")["off"] == pytest.approx(0.00685, abs=5e-6)
    assert screen(result, "train_rollout_kl")["on"] == pytest.approx(0.000238, abs=5e-7)
    assert screen(result, "train_rollout_kl")["off"] == pytest.approx(0.000239, abs=1e-6)
    # three of the four AKLR-on engines could not freeze their GC, none of the AKLR-off ones
    assert result["health"]["freeze_gc_failed_count"] == {"off": 0, "on": 3}
    assert result["health"]["engines_ready"] == {"off": 4, "on": 4}
    assert result["health"]["engine_startup_s"] == {"off": 133.2, "on": 227.9}
    tolerated = result["checks"]["3_weight_epochs_and_no_traceback"]["tolerated_warnings"]
    assert tolerated == {"off": {}, "on": {"post-warmup freeze_gc failed": 3}}


def test_the_g3_pair_of_20261216_under_the_upgraded_verdict(replay):
    result = replay_verdict(replay)
    checks = result["checks"]
    screened = checks["4_convergence_risk_screen"]
    assert screened["pass"] and "preliminary risk screening" in screened["positioning"]
    assert screened["window_steps"] == list(range(3, 12))
    assert screened["not_logged"] == ["policy_entropy", "tis_clip_ratio"] and screened["alarms"] == []
    kl = screen(result, "train_rollout_kl")
    assert kl["second_half_over_first_half"]["first_half_steps"] == [3, 4, 5, 6]
    assert kl["second_half_over_first_half"]["second_half_steps"] == [7, 8, 9, 10, 11]
    assert kl["second_half_over_first_half"]["on"] == pytest.approx(1.03, abs=0.01)
    assert checks["5_steady_state"]["state"] == "OK"
    assert checks["6_e2e_no_regression"]["pass"] and checks["6_e2e_no_regression"]["delta_pct"] == -2.63
    # no generation-side fields in a Miles log yet: named as such, and the degrade says what judges instead
    for arm_name in ("off", "on"):
        active = result["rollout_active_tok_per_gpu_s"][arm_name]
        assert active["status"] == "NOT_INSTRUMENTED" and active["value"] is None
        assert active["missing_fields"] == sorted(log_parser.GEN_FIELDS)
    gain = checks["8_rollout_net_gain"]
    assert gain["state"] == "NOT_JUDGED" and gain["ruler_a"]["state"] == "NOT_PROVIDED" and gain["pass"]
    assert "degraded" in gain["basis"]
    # the memory bound compares the level held by default (the 95th percentile of the 10 s samples): the arms
    # differ by 0.67 GiB, and the job passes
    hbm = checks["7_rollout_peak_hbm"]
    assert (hbm["stat"], hbm["on_minus_off_gib"], hbm["pass"]) == ("p95", 0.67, True)
    assert hbm["p95_gib"] == {"off": 215.67, "on": 216.34}
    assert result["failed_checks"] == []
    assert result["state"] == "PASS" and result["exit_code"] == 0
    assert replay_verdict(replay, "--hbm-stat", "p95")["checks"]["7_rollout_peak_hbm"] == hbm
    # by the highest sample the job does not hold: one 10 s sample of the AKLR-on arm is 8.15 GiB above the
    # AKLR-off arm's highest
    peak = replay_verdict(replay, "--hbm-stat", "peak")
    assert peak["checks"]["7_rollout_peak_hbm"]["on_minus_off_gib"] == 8.15
    assert peak["failed_checks"] == ["7_rollout_peak_hbm"]
    assert peak["state"] == "FAIL" and peak["exit_code"] == 1


def test_a_fully_async_run_json_names_what_is_not_instrumented(replay):
    run = json.loads((replay / f"{ON_ID}.json").read_text())
    rollout = run["rollout_metrics"]
    assert (
        rollout["online_tok_per_gpu_s"] is None
        and rollout["online_tok_per_gpu_s_status"] == "NOT_INSTRUMENTED"
    )
    assert rollout["rollout_active_tok_per_gpu_s"] is None
    assert rollout["rollout_active"]["status"] == "NOT_INSTRUMENTED"
    assert rollout["rollout_active"]["missing_fields"] == sorted(log_parser.GEN_FIELDS)
    assert run["health_metrics"]["engine_startup_s"] == 227.9
    assert run["health_metrics"]["freeze_gc_failed_count"] == 3
    # what the regime reads is in the per-step rows: the buffer depth after each step took its batch
    off = json.loads((replay / f"{OFF_ID}.json").read_text())
    assert [r["queue_size"] for r in off["per_step"][:6]] == [0, 16, 12, 2, 0, 0]
    assert all(r["tis_clip_ratio"] is None and r["policy_entropy"] == 0.0 for r in off["per_step"])


# ------------------------------------------------------------------ steady state: backlog, train_bound, top-up


def test_a_healthy_rollout_bound_pair_passes(tmp_path):
    result = judge(tmp_path, arm(), arm())
    assert result["state"] == "PASS" and result["exit_code"] == 0 and result["regime"] == "rollout_bound"
    assert result["checks"]["5_steady_state"]["common_legal_steady_steps"] == list(range(3, 12))


def test_engines_that_out_produce_the_trainer_are_a_steady_state_and_kept(tmp_path):
    """The optimisation worked: the AKLR-on engines fill the buffer faster than training empties it, so from step 1
    on the trainer never waits and finds the buffer full. Those steps are not a backlog."""
    on = arm(each=lambda n: {"rollout_s": 0.002, "step_time_s": 62.0, "queue_size": 16} if n else None)
    result = judge(tmp_path, arm(), on)
    steady = result["checks"]["5_steady_state"]
    assert steady["state"] == "OK" and steady["common_legal_steady_steps"] == list(range(3, 12))
    assert (
        steady["arms"]["on"]["regime"] == "train_bound" and steady["arms"]["off"]["regime"] == "rollout_bound"
    )
    assert steady["arms"]["on"]["backlog_steps"] == []
    assert set(steady["arms"]["on"]["classes"].values()) == {"cold_start", "train_bound"}
    # one arm waits for its engines and the other is capped by training: the pair is mixed, and the joint criteria
    # (the stricter ones) apply; no ruler A was given, so the gain is not judged
    assert result["regime"] == "mixed" and result["state"] == "PASS"
    gain = result["checks"]["8_rollout_net_gain"]
    assert gain["state"] == "NOT_JUDGED" and "degraded (mixed" in gain["basis"]
    # both arms capped by training: neither step time can show a rollout gain, and ruler A alone judges it
    both = judge(tmp_path, on, on)
    assert (
        both["regime"] == "train_bound" and "ruler A alone" in both["checks"]["8_rollout_net_gain"]["basis"]
    )


def test_a_backlog_that_drains_is_not_train_bound(tmp_path):
    """Step 0 was slow, the buffer filled, and the next steps empty it: the depth falls 16, 12, 2, 0 and then the
    trainer waits. Those steps are dropped; the ones after are rollout_bound."""
    depth = {1: 16, 2: 12, 3: 2, 4: 0}
    off = arm(
        each=lambda n: (
            {"rollout_s": 0.002, "step_time_s": 70.0, "queue_size": depth[n]} if n in depth else None
        )
    )
    result = judge(tmp_path, off, arm())
    steady = result["checks"]["5_steady_state"]
    assert steady["arms"]["off"]["backlog_steps"] == [1, 2, 3, 4]
    assert (
        steady["common_legal_steady_steps"] == [5, 6, 7, 8, 9, 10, 11] and result["regime"] == "rollout_bound"
    )
    assert result["reported_not_gated"]["backlog_steps_in_gate_window"] == {"off": [3, 4], "on": []}
    assert result["state"] == "PASS"


def test_a_step_that_found_its_batch_ready_after_the_buffer_was_emptied_is_steady(tmp_path):
    """A wait empties the buffer, so a later step that does not wait trained on what was produced since."""
    on = arm(each=lambda n: {"rollout_s": 0.3, "queue_size": 1} if n in (6, 9) else None)
    steady = judge(tmp_path, arm(), on)["checks"]["5_steady_state"]
    assert (
        steady["arms"]["on"]["classes"]["6"] == "steady_batch_ready"
        and steady["arms"]["on"]["backlog_steps"] == []
    )
    assert steady["common_legal_steady_steps"] == list(range(3, 12))
    assert (
        steady["arms"]["on"]["regime"] == "rollout_bound"
    )  # no step of it is shown train_bound by the buffer


def test_too_few_steady_steps_ask_for_one_top_up(tmp_path):
    result = judge(tmp_path, backlog_until(8, 12), arm())
    steady = result["checks"]["5_steady_state"]
    assert steady["common_legal_steady_steps"] == [9, 10, 11]
    assert result["state"] == "NEEDS_TOPUP" and result["exit_code"] == 3 and not result["pass"]
    topup = steady["topup"]
    assert (topup["total_steps"], topup["added_steps"], topup["max_steps"], topup["times_allowed"]) == (
        18,
        6,
        18,
        1,
    )
    assert "continue each arm's run" in topup["how"] and "not a top-up" in topup["how"]
    assert result["failed_checks"] == []  # nothing failed: the pair is short, not wrong


def test_the_top_up_never_passes_the_cap(tmp_path):
    result = judge(tmp_path, backlog_until(13, 16), arm(16))
    assert result["state"] == "NEEDS_TOPUP"
    assert result["checks"]["5_steady_state"]["topup"]["total_steps"] == 18
    assert result["checks"]["5_steady_state"]["topup"]["added_steps"] == 2


def test_a_backlog_that_outlasts_the_top_up_is_insufficient_and_not_a_pass(tmp_path):
    result = judge(tmp_path, backlog_until(13, 18), arm(18), "--topup-done")
    steady = result["checks"]["5_steady_state"]
    assert steady["common_legal_steady_steps"] == [14, 15, 16, 17]
    assert result["state"] == "INSUFFICIENT_STEADY_STEPS" and result["exit_code"] == 4 and not result["pass"]
    assert "top-up" in steady["reason"] and "topup" not in steady


def test_no_second_top_up_and_none_above_the_cap(tmp_path):
    # the same short pair without the flag, already at the cap: there is no step left to add
    result = judge(tmp_path, backlog_until(13, 18), arm(18))
    assert result["state"] == "INSUFFICIENT_STEADY_STEPS"
    assert "cap" in result["checks"]["5_steady_state"]["reason"]


def test_a_top_up_that_reaches_six_steady_steps_passes(tmp_path):
    result = judge(tmp_path, backlog_until(8, 18), arm(18), "--topup-done")
    assert result["checks"]["5_steady_state"]["num_common_legal_steady_steps"] == 9
    assert result["state"] == "PASS"


def test_a_failed_check_is_a_fail_however_few_steady_steps(tmp_path):
    on = arm(each=lambda n: {"abs_diff": 0.02})
    result = judge(tmp_path, backlog_until(8, 12), on)
    assert result["state"] == "FAIL" and result["failed_checks"] == ["4_convergence_risk_screen"]


def test_a_run_that_never_waits_and_never_fills_the_buffer_is_a_backlog(tmp_path):
    """Twelve steps were not enough to drain what step 0 left: nothing says the engines out-produce training."""
    on = arm(each=lambda n: {"rollout_s": 0.002, "queue_size": max(14 - n, 1)} if n else None)
    result = judge(tmp_path, arm(), on)
    assert result["checks"]["5_steady_state"]["arms"]["on"]["backlog_steps"] == list(range(1, 12))
    assert result["state"] == "NEEDS_TOPUP"


def test_train_bound_needs_the_buffer_full_for_three_steps_running(tmp_path):
    two = arm(each=lambda n: {"rollout_s": 0.002, "queue_size": 16 if n >= 10 else 5} if n else None)
    three = arm(each=lambda n: {"rollout_s": 0.002, "queue_size": 16 if n >= 9 else 5} if n else None)
    assert g3_verdict.classify_arm(two, skip=3)["legal_steady_steps"] == []
    info = g3_verdict.classify_arm(three, skip=3)
    assert info["legal_steady_steps"] == [9, 10, 11] and info["backlog_steps"] == list(range(1, 9))


def test_without_any_buffer_depth_a_run_that_never_waited_is_not_determined(tmp_path):
    never_waits = arm(each=lambda n: {"rollout_s": 0.002, "queue_size": None} if n else {"queue_size": None})
    info = g3_verdict.classify_arm(never_waits, skip=3)
    assert info["signals"]["queue_size"] == "NOT_LOGGED" and "undetermined" in info["signals"]["rule"]
    assert info["legal_steady_steps"] == [] and set(info["classes"].values()) == {
        "cold_start",
        "undetermined",
    }
    result = judge(tmp_path, never_waits, never_waits)
    assert result["state"] == "NEEDS_TOPUP" and result["regime"] is None
    # what Miles does not log is named, not guessed
    assert (
        info["signals"]["batches_produced"] == "NOT_LOGGED"
        and info["signals"]["producer_blocked_s"] == "NOT_LOGGED"
    )


def test_one_step_without_its_buffer_depth_does_not_turn_a_draining_backlog_into_train_bound(tmp_path):
    whole = arm(each=draining)
    assert judge(tmp_path, whole, whole)["checks"]["5_steady_state"]["common_legal_steady_steps"] == []
    holed = arm(each=lambda n: {**draining(n), "queue_size": None} if n == 2 else draining(n))
    info = g3_verdict.classify_arm(holed, skip=3)
    assert info["legal_steady_steps"] == [] and info["backlog_steps"] == list(range(1, 12))
    assert info["signals"]["queue_size"] == "logged on 10 of 11 steps" and info["signals"][
        "steps_without_queue_size"
    ] == [2]
    result = judge(tmp_path, holed, holed)
    assert (result["state"], result["regime"]) == ("NEEDS_TOPUP", None)


def test_a_step_whose_depth_is_not_logged_is_not_known_to_have_been_full(tmp_path):
    full = lambda n: {"rollout_s": 0.002, "queue_size": 16} if n else None  # noqa: E731
    assert g3_verdict.classify_arm(arm(each=full), skip=3)["legal_steady_steps"] == list(range(1, 12))[2:]
    # the depth of step 9 is missing: it ends the run of steps seen full. Steps 1-8 are such a run and stand;
    # steps 10-11 are two, not three, and step 9 itself is not known to have been full
    holed = arm(each=lambda n: {**full(n), "queue_size": None} if n == 9 else full(n))
    info = g3_verdict.classify_arm(holed, skip=3)
    assert info["legal_steady_steps"] == list(range(3, 9))
    assert [info["classes"][str(n)] for n in (8, 9, 10, 11)] == ["train_bound"] + ["cold_start_backlog"] * 3
    # missing early in the run, the steps seen full after it are still a steady state
    early = arm(each=lambda n: {**full(n), "queue_size": None} if n in (1, 2) else full(n))
    assert g3_verdict.classify_arm(early, skip=3)["legal_steady_steps"] == list(range(3, 12))


def test_waits_and_ready_batches_mixed_are_told_apart_step_by_step(tmp_path):
    def mixed(n):
        if n in (1, 2, 3):
            return {
                "rollout_s": 0.01,
                "queue_size": None,
            }  # before the first wait: a backlog, depth or no depth
        if n in (6, 9):
            return {
                "rollout_s": 0.3,
                "queue_size": None,
            }  # found its batch ready after the buffer was emptied
        return None

    info = g3_verdict.classify_arm(arm(each=mixed), skip=3)
    assert info["backlog_steps"] == [1, 2, 3] and info["legal_steady_steps"] == list(range(4, 12))
    assert [info["classes"][str(n)] for n in (5, 6, 9)] == [
        "rollout_bound",
        "steady_batch_ready",
        "steady_batch_ready",
    ]
    assert g3_verdict.arm_regime(info["classes"], info["legal_steady_steps"]) == "rollout_bound"


# ------------------------------------------------------------------ the convergence-risk screen


def test_the_screen_says_what_it_is(tmp_path):
    result = judge(tmp_path, arm(), arm())
    assert "preliminary risk screening" in result["convergence_screen_positioning"]
    assert "does not prove" in result["checks"]["4_convergence_risk_screen"]["positioning"]


@pytest.mark.parametrize(
    ("off_value", "on_value", "passes"),
    [
        (0.0068, 0.0068, True),
        (0.0068, 0.0078, True),  # exactly +0.0010 above the off arm, and below the red line
        (0.0064, 0.0076, False),  # below the red line, but +0.0012 above the off arm
        (0.0085, 0.0085, False),  # no worse than the off arm, but above the red line
        (0.0079, 0.0080, True),
    ],
)
def test_abs_diff_holds_a_red_line_and_a_margin_over_the_off_arm(tmp_path, off_value, on_value, passes):
    result = judge(tmp_path, arm(abs_diff=off_value), arm(abs_diff=on_value))
    assert (screen(result, "abs_diff")["status"] == "PASS") is passes
    assert (result["state"] == "PASS") is passes


@pytest.mark.parametrize(
    ("off_value", "on_value", "failed"),
    [
        (0.00024, 0.00024, []),
        (0.00024, 0.00030, []),  # the red line and 1.25x, both exactly
        (0.00020, 0.00026, ["on_over_off_max"]),  # 1.3x the off arm, though below the red line
        (0.00031, 0.00031, ["on_max"]),
        (0.00020, 0.00032, ["on_max", "on_over_off_max"]),
    ],
)
def test_kl_holds_a_red_line_and_a_ratio_to_the_off_arm(tmp_path, off_value, on_value, failed):
    result = judge(tmp_path, arm(train_rollout_kl=off_value), arm(train_rollout_kl=on_value))
    assert screen(result, "train_rollout_kl")["failed"] == failed
    assert (result["state"] == "PASS") is (not failed)


@pytest.mark.parametrize(
    ("late", "diverges"), [(0.000200, False), (0.000238, False), (0.000240, True), (0.00028, True)]
)
def test_a_kl_that_drifts_up_over_the_run_fails_though_its_mean_is_fine(tmp_path, late, diverges):
    """Steps 3-6 at 0.00016, steps 7-11 at `late`: 1.5x or more is a drift, whatever the mean."""
    on = arm(each=lambda n: {"train_rollout_kl": 0.00016 if n < 7 else late})
    result = judge(tmp_path, arm(train_rollout_kl=0.00022), on)
    kl = screen(result, "train_rollout_kl")
    assert kl["on"] <= 0.00030 and kl["on_over_off"] <= 1.25
    assert kl["second_half_over_first_half"]["status"] == "CHECKED"
    assert (kl["failed"] == ["second_half_over_first_half"]) is diverges
    assert (result["state"] == "FAIL") is diverges


def test_tis_clip_ratio_is_screened_when_logged_and_named_when_not(tmp_path):
    absent = judge(tmp_path, arm(), arm())
    assert screen(absent, "tis_clip_ratio")["status"] == "NOT_LOGGED" and absent["state"] == "PASS"
    assert "tis_clip_ratio" in absent["checks"]["4_convergence_risk_screen"]["not_logged"]
    within = judge(tmp_path, arm(tis_clip_ratio=0.05), arm(tis_clip_ratio=0.07))
    assert screen(within, "tis_clip_ratio")["status"] == "PASS"
    beyond = judge(tmp_path, arm(tis_clip_ratio=0.05), arm(tis_clip_ratio=0.08))
    assert screen(beyond, "tis_clip_ratio")["status"] == "FAIL" and beyond["state"] == "FAIL"
    assert screen(beyond, "tis_clip_ratio")["on_minus_off"] == pytest.approx(0.03)


def test_a_gradient_spike_fails(tmp_path):
    spike = judge(tmp_path, arm(), arm(each=lambda n: {"grad_norm": 0.36} if n == 8 else None))
    assert screen(spike, "grad_norm")["failed"] == ["no_spike"] and screen(spike, "grad_norm")[
        "spike_steps"
    ] == [8]
    assert spike["state"] == "FAIL"
    below = judge(tmp_path, arm(), arm(each=lambda n: {"grad_norm": 0.34} if n == 8 else None))
    assert screen(below, "grad_norm")["status"] == "PASS"


def test_a_gradient_that_is_not_finite_fails_on_whichever_step(tmp_path):
    # step 1 is outside the gate window: a NaN there is still a NaN
    result = judge(tmp_path, arm(), arm(each=lambda n: {"grad_norm": float("nan")} if n == 1 else None))
    assert screen(result, "grad_norm")["failed"] == ["finite"] and screen(result, "grad_norm")[
        "non_finite_steps"
    ] == [1]
    assert result["state"] == "FAIL"


def test_a_dead_gradient_fails(tmp_path):
    result = judge(tmp_path, arm(), arm(grad_norm=0.0))
    assert screen(result, "grad_norm")["failed"] == ["not_all_zero"] and result["state"] == "FAIL"
    # one step of all-equal rewards (no advantage, almost no gradient) is not a dead gradient
    one = judge(tmp_path, arm(), arm(each=lambda n: {"grad_norm": 2.5e-5} if n == 4 else None))
    assert screen(one, "grad_norm")["status"] == "PASS"


def test_an_entropy_collapse_fails_when_the_entropy_is_logged(tmp_path):
    not_logged = judge(tmp_path, arm(), arm())
    assert screen(not_logged, "policy_entropy")["status"] == "NOT_LOGGED"
    held = judge(tmp_path, arm(policy_entropy=0.40), arm(policy_entropy=0.35))
    assert screen(held, "policy_entropy")["status"] == "PASS"
    collapsed = judge(tmp_path, arm(policy_entropy=0.40), arm(policy_entropy=0.33))
    assert screen(collapsed, "policy_entropy")["status"] == "FAIL" and collapsed["state"] == "FAIL"
    assert screen(collapsed, "policy_entropy")["on_over_off"] == pytest.approx(0.825)
    # an AKLR-on arm whose logged entropy is flat zero against a real one is the collapse itself, not NOT_LOGGED
    zero = judge(tmp_path, arm(policy_entropy=0.40), arm(policy_entropy=0.0))
    assert screen(zero, "policy_entropy")["status"] == "FAIL"


@pytest.mark.parametrize(
    ("length", "passes"), [(8000.0, True), (6900.0, True), (6700.0, False), (9300.0, False)]
)
def test_a_response_length_that_drifts_from_the_off_arm_fails(tmp_path, length, passes):
    result = judge(tmp_path, arm(), arm(mean_response_len=length), "--max-e2e-regression-pct", "100")
    assert (screen(result, "mean_response_len")["status"] == "PASS") is passes
    assert (result["state"] == "PASS") is passes


def test_a_reward_collapse_raises_an_alarm_and_blocks_nothing(tmp_path):
    result = judge(tmp_path, arm(raw_reward=0.10), arm(raw_reward=0.04))
    reward = screen(result, "raw_reward")
    assert reward["status"] == "ALARM" and reward["soft"] and reward["on_over_off"] == pytest.approx(0.4)
    assert result["checks"]["4_convergence_risk_screen"]["alarms"] == ["raw_reward"]
    assert result["checks"]["4_convergence_risk_screen"]["pass"] and result["state"] == "PASS"
    lower = judge(tmp_path, arm(raw_reward=0.10), arm(raw_reward=0.06))
    assert (
        screen(lower, "raw_reward")["status"] == "PASS"
    )  # lower, not collapsed: a few steps' reward is noise


# ------------------------------------------------------------------ throughput and memory


@pytest.mark.parametrize(("step_time", "passes"), [(95.0, True), (97.5, True), (98.5, False)])
def test_e2e_tok_per_gpu_s_may_not_fall_three_percent_below_the_off_arm(tmp_path, step_time, passes):
    on = arm(each=lambda n: {"step_time_s": step_time} if n else None)
    result = judge(tmp_path, arm(), on)
    e2e = result["checks"]["6_e2e_no_regression"]
    assert e2e["off"] == pytest.approx(128 * 8000 / (95.0 * 8), abs=0.05)
    assert e2e["pass"] is passes and (result["state"] == "PASS") is passes


def test_shorter_responses_are_not_a_faster_run(tmp_path):
    """The step got 5% shorter because the responses got 10% shorter: fewer tokens per GPU-second, not more."""
    on = arm(each=lambda n: {"step_time_s": 90.25, "mean_response_len": 7200.0} if n else None)
    e2e = judge(tmp_path, arm(), on)["checks"]["6_e2e_no_regression"]
    assert e2e["delta_pct"] == pytest.approx(-5.26, abs=0.02) and not e2e["pass"]


def test_rollout_memory_may_not_grow_four_gib_over_the_off_arm(tmp_path):
    """The level held (p95) is what is compared unless the highest sample is asked for (--hbm-stat peak)."""
    off = {"rollout_peak_hbm_gib": 245.0, "rollout_p95_hbm_gib": 215.0, "hbm_sample_period_s": 10}
    grown = judge(
        tmp_path,
        arm(),
        arm(),
        off_metrics=off,
        on_metrics={"rollout_peak_hbm_gib": 245.5, "rollout_p95_hbm_gib": 219.5},
    )
    assert grown["state"] == "FAIL" and grown["failed_checks"] == ["7_rollout_peak_hbm"]
    assert grown["checks"]["7_rollout_peak_hbm"]["stat"] == "p95"
    held = judge(
        tmp_path,
        arm(),
        arm(),
        off_metrics=off,
        on_metrics={"rollout_peak_hbm_gib": 253.0, "rollout_p95_hbm_gib": 219.0},
    )
    assert held["state"] == "PASS" and held["checks"]["7_rollout_peak_hbm"]["on_minus_off_gib"] == 4.0
    # the same pairs by their highest samples: the first holds (+0.5 GiB), the second does not (+8 GiB)
    spike = {"rollout_peak_hbm_gib": 253.0, "rollout_p95_hbm_gib": 219.0}
    by_peak = judge(tmp_path, arm(), arm(), "--hbm-stat", "peak", off_metrics=off, on_metrics=spike)
    assert by_peak["failed_checks"] == ["7_rollout_peak_hbm"]
    assert by_peak["checks"]["7_rollout_peak_hbm"]["on_minus_off_gib"] == 8.0
    level = {"rollout_peak_hbm_gib": 245.5, "rollout_p95_hbm_gib": 219.5}
    assert (
        judge(tmp_path, arm(), arm(), "--hbm-stat", "peak", off_metrics=off, on_metrics=level)["state"]
        == "PASS"
    )
    no_samples = judge(tmp_path, arm(), arm())
    assert (
        no_samples["checks"]["7_rollout_peak_hbm"]["status"] == "NO_MEM_DATA"
        and no_samples["state"] == "PASS"
    )


# ------------------------------------------------------------------ Rollout Active tok/GPU/s and the degrade


def test_rollout_active_is_tokens_over_the_time_generation_was_running():
    rows = [
        {
            "step": n,
            "step_time_s": 100.0,
            "gen_output_tokens": 1_000_000.0,
            "gen_paused_weight_sync_s": 4.0,
            "gen_queue_full_idle_s": 16.0,
        }
        for n in range(3, 9)
    ]
    active = log_parser.rollout_active(rows, range(3, 9), n_rollout_gpus=4)
    # 6e6 tokens over 4 GPUs x (600 s wall - 24 s paused - 96 s blocked on a full buffer)
    assert active["status"] == "MEASURED" and active["value"] == pytest.approx(6e6 / (4 * 480), abs=0.05)
    assert active["active_gen_s"] == 480.0 and active["missing_fields"] == []
    # the rollout side's own wall time is used when it logs one
    own = log_parser.rollout_active([r | {"gen_wall_s": 90.0} for r in rows], range(3, 9))
    assert own["window_wall_s"] == 540.0 and own["value"] == pytest.approx(6e6 / (4 * 420), abs=0.05)
    # only the steps of the window count
    assert log_parser.rollout_active(rows, [3, 4])["output_tokens"] == 2_000_000.0


def test_a_step_without_a_generation_side_field_leaves_it_not_instrumented():
    rows = [
        {
            "step": n,
            "step_time_s": 100.0,
            "gen_output_tokens": 1e6,
            "gen_paused_weight_sync_s": 4.0,
            "gen_queue_full_idle_s": 0.0,
        }
        for n in range(3, 9)
    ]
    rows[2]["gen_queue_full_idle_s"] = None
    active = log_parser.rollout_active(rows, range(3, 9))
    assert active["status"] == "NOT_INSTRUMENTED" and active["value"] is None
    assert active["missing_fields"] == [log_parser.GEN_QUEUE_FULL_IDLE_S]
    assert log_parser.rollout_active(rows, [])["status"] == "NO_STEADY_STEPS"


def test_the_parser_reads_the_generation_side_fields_once_a_log_carries_them(tmp_path):
    lines = []
    for n in range(5):
        lines += [
            f"(RolloutExecutor pid=1) [2026-01-01 00:{n:02d}:00.000 rollout_executor] metrics.py:99 - perf {n}: "
            f"{{'perf/rollout_time': 30.0, 'rollout/response_len/mean': 8000.0, 'rollout/num_training_samples': 128, "
            f"'rollout/fully_async/queue_size': 0, 'rollout/gen/output_tokens': 900000, "
            f"'rollout/gen/paused_weight_sync_s': 4.0, 'rollout/gen/queue_full_idle_s': 6.0}}",
            f"(MegatronTrainRayActor pid=2) [2026-01-01 00:{n:02d}:50.000 actor] perf.py:64 - perf {n}: "
            f"{{'perf/step_time': 100.0, 'perf/update_weights_time': 3.8}}",
        ]
    log = tmp_path / "run.log"
    log.write_text("\n".join(lines) + "\n")
    out = tmp_path / "run.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "profilers" / "parse_baseline_logs.py"),
            "--log",
            str(log),
            "--mode",
            "async",
            "--skip-first",
            "1",
            "--export-run-json",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    rollout = json.loads(out.read_text())["rollout_metrics"]
    assert rollout["online_tok_per_gpu_s_status"] == "MEASURED"
    assert rollout["rollout_active"]["steps"] == [1, 2, 3, 4]
    assert rollout["rollout_active_tok_per_gpu_s"] == pytest.approx(
        4 * 900000 / (4 * (400 - 16 - 24)), abs=0.05
    )


def test_rollout_bound_and_instrumented_rollout_active_and_e2e_judge_the_gain(tmp_path):
    off = arm(each=instrumented(1_000_000.0))
    faster = arm(each=instrumented(1_000_000.0, step_time_s=90.0, rollout_s=25.0))
    result = judge(tmp_path, off, faster)
    gain = result["checks"]["8_rollout_net_gain"]
    assert gain["rollout_active_status"] == "MEASURED" and gain["state"] == "GAIN_CONFIRMED"
    assert gain["rollout_active_delta_pct"] == pytest.approx((91.0 / 86.0 - 1) * 100, abs=0.02)
    assert "Rollout Active" in gain["basis"] and result["state"] == "PASS"
    same = judge(tmp_path, off, arm(each=instrumented(1_000_000.0)), "--require-rollout-gain")
    assert same["checks"]["8_rollout_net_gain"]["state"] == "NOT_CONFIRMED" and same["state"] == "FAIL"


def test_rollout_bound_and_not_instrumented_ruler_a_e2e_and_the_wait_judge_together(tmp_path):
    faster = arm(each=lambda n: {"step_time_s": 90.0, "rollout_s": 25.0} if n else None)
    confirmed = sweep_verdict(tmp_path, ("incremental", "GAIN_CONFIRMED"), ("global", "GAIN_CONFIRMED"))
    result = judge(tmp_path, arm(), faster, "--sweep-verdict", confirmed, "--require-rollout-gain")
    gain = result["checks"]["8_rollout_net_gain"]
    assert gain["rollout_active_status"] == "NOT_INSTRUMENTED" and "degraded" in gain["basis"]
    assert gain["state"] == "GAIN_CONFIRMED" and gain["ruler_a"]["judged_on"] == ["global", "incremental"]
    assert result["state"] == "PASS"
    # ruler A alone is not enough here: the pair itself must agree
    flat = judge(tmp_path, arm(), arm(), "--sweep-verdict", confirmed)
    assert flat["checks"]["8_rollout_net_gain"]["state"] == "NOT_CONFIRMED" and flat["state"] == "PASS"
    required = judge(tmp_path, arm(), arm(), "--sweep-verdict", confirmed, "--require-rollout-gain")
    assert required["state"] == "FAIL" and required["failed_checks"] == ["8_rollout_net_gain"]
    # and the pair alone is not enough either
    unconfirmed = sweep_verdict(tmp_path, ("incremental", "INCONCLUSIVE"), ("global", "GAIN_CONFIRMED"))
    result = judge(tmp_path, arm(), faster, "--sweep-verdict", unconfirmed)
    assert result["checks"]["8_rollout_net_gain"]["state"] == "NOT_CONFIRMED"


def test_train_bound_ruler_a_alone_judges_the_gain_and_the_pair_only_may_not_regress(tmp_path):
    on = arm(each=lambda n: {"rollout_s": 0.002, "step_time_s": 62.0, "queue_size": 16} if n else None)
    confirmed = sweep_verdict(tmp_path, ("ablation", "GAIN_CONFIRMED"))
    result = judge(tmp_path, arm(), on, "--sweep-verdict", confirmed, "--require-rollout-gain")
    gain = result["checks"]["8_rollout_net_gain"]
    # the AKLR-off arm waits for its engines and the AKLR-on arm no longer does: a mixed pair, judged jointly, and
    # here ruler A, E2E tok/GPU/s and the exposed wait all say so
    assert result["regime"] == "mixed" and "degraded (mixed" in gain["basis"]
    assert gain["state"] == "GAIN_CONFIRMED" and result["state"] == "PASS"
    both = judge(tmp_path, on, on, "--sweep-verdict", confirmed, "--require-rollout-gain")
    assert (
        both["regime"] == "train_bound" and "ruler A alone" in both["checks"]["8_rollout_net_gain"]["basis"]
    )
    assert both["checks"]["8_rollout_net_gain"]["state"] == "GAIN_CONFIRMED" and both["state"] == "PASS"
    # generation-side fields would not change the judge: training caps the step either way
    both_bound = arm(
        each=lambda n: (
            {"rollout_s": 0.002, "step_time_s": 62.0, "queue_size": 16} | instrumented(1e6)(n) if n else None
        )
    )
    inconclusive = sweep_verdict(tmp_path, ("ablation", "INCONCLUSIVE"))
    result = judge(tmp_path, both_bound, both_bound, "--sweep-verdict", inconclusive)
    gain = result["checks"]["8_rollout_net_gain"]
    assert gain["rollout_active_status"] == "MEASURED" and "ruler A alone" in gain["basis"]
    assert gain["state"] == "NOT_CONFIRMED" and result["state"] == "PASS"
    assert (
        judge(tmp_path, both_bound, both_bound, "--sweep-verdict", inconclusive, "--require-rollout-gain")[
            "state"
        ]
        == "FAIL"
    )
    # ruler B still gates what it can: the pair may not lose 3% of E2E tok/GPU/s
    slower = arm(each=lambda n: {"rollout_s": 0.002, "step_time_s": 66.0, "queue_size": 16} if n else None)
    result = judge(tmp_path, on, slower, "--sweep-verdict", confirmed)
    assert result["regime"] == "train_bound" and result["failed_checks"] == ["6_e2e_no_regression"]


@pytest.mark.parametrize("role", ["incremental", "ablation", "global"])
def test_a_regression_ruler_a_found_fails_the_gate_in_either_regime(tmp_path, role):
    regressed = sweep_verdict(tmp_path, (role, "REGRESSION"))
    for on in (arm(), arm(each=lambda n: {"rollout_s": 0.002, "queue_size": 16} if n else None)):
        result = judge(tmp_path, arm(), on, "--sweep-verdict", regressed)
        assert result["checks"]["8_rollout_net_gain"]["state"] == "REGRESSION"
        assert result["state"] == "FAIL" and result["failed_checks"] == ["8_rollout_net_gain"]


def test_a_sweep_verdict_that_cannot_be_read_is_not_taken_for_no_regression(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"gate": "sweep_verdict", "comparisons": [{"role": "global", "overall": "GREEN"}]}')
    result = judge(tmp_path, arm(), arm(), "--sweep-verdict", str(path))
    assert (
        result["checks"]["8_rollout_net_gain"]["ruler_a"]["state"] == "UNREADABLE"
        and result["state"] == "FAIL"
    )
    result = judge(tmp_path, arm(), arm(), "--sweep-verdict", str(tmp_path / "absent.json"))
    assert result["state"] == "FAIL"


# ------------------------------------------------------------------ the checks the gate had before, and its exit


def test_a_run_that_did_not_finish_or_did_not_hook_fails(tmp_path):
    short = judge(tmp_path, arm(), arm(10), steps=12)
    assert "1_both_runs_finished" in short["failed_checks"] and short["state"] == "FAIL"
    result = judge(tmp_path, arm(), arm())
    (tmp_path / "g3_aklr_on.log").write_text(
        "\n".join(engine_lines()) + "\n"
    )  # an AKLR-on log with no AKLR in it
    args = g3_verdict.build_parser().parse_args(
        ["--logs", str(tmp_path), "--out", str(tmp_path / "g3"), "--off-id", "off", "--on-id", "on"]
    )
    unhooked = g3_verdict.verdict(args)
    assert result["state"] == "PASS" and unhooked["state"] == "FAIL"
    assert {"2_aklr_hooked_and_traced", "3_weight_epochs_and_no_traceback"} <= set(unhooked["failed_checks"])


def test_the_command_exits_with_the_state(tmp_path):
    judge(tmp_path, backlog_until(8, 12), arm())  # leaves the pair's files under tmp_path
    command = [
        sys.executable,
        str(ROOT / "gates" / "g3_verdict.py"),
        "--logs",
        str(tmp_path),
        "--out",
        str(tmp_path / "g3"),
        "--off-id",
        "off",
        "--on-id",
        "on",
    ]
    asked = subprocess.run(command, capture_output=True, text=True)
    assert asked.returncode == 3 and json.loads(asked.stdout)["state"] == "NEEDS_TOPUP"
    written = json.loads((tmp_path / "g3" / "g3_e2e_ab.json").read_text())
    assert (
        written["state"] == "NEEDS_TOPUP"
        and written["checks"]["5_steady_state"]["topup"]["total_steps"] == 18
    )
    final = subprocess.run([*command, "--topup-done"], capture_output=True, text=True)
    assert final.returncode == 4 and json.loads(final.stdout)["state"] == "INSUFFICIENT_STEADY_STEPS"
    relaxed = subprocess.run([*command, "--min-steady-steps", "3"], capture_output=True, text=True)
    assert relaxed.returncode == 0 and json.loads(relaxed.stdout)["pass"] is True


# ------------------------------------------------------------------ what a missing field may not turn into a pass


def test_a_log_without_the_exposed_wait_has_no_steady_step_and_is_not_train_bound(tmp_path):
    """Without perf/rollout_time nothing says which steps waited: read as "never waited" it would be train_bound."""
    blind = arm(each=lambda n: {"rollout_s": None, "queue_size": None} if n else None)
    result = judge(tmp_path, blind, blind)
    state = result["checks"]["5_steady_state"]
    assert state["common_legal_steady_steps"] == [] and result["regime"] is None
    assert state["arms"]["on"]["signals"]["exposed_wait_rollout_s"] == "NOT_LOGGED"
    assert result["state"] == "NEEDS_TOPUP" and not result["pass"]


def test_memory_samples_of_one_arm_alone_fail_the_memory_bound(tmp_path):
    result = judge(tmp_path, arm(), arm(), on_metrics={"rollout_peak_hbm_gib": 250.0})
    check = result["checks"]["7_rollout_peak_hbm"]
    assert not check["pass"] and "one arm has memory samples" in check["error"] and result["state"] == "FAIL"
    assert judge(tmp_path, arm(), arm())["checks"]["7_rollout_peak_hbm"]["status"] == "NO_MEM_DATA"
    # both arms sampled, and neither run JSON holds the statistic compared by default: not "no data"
    peaks = {"rollout_peak_hbm_gib": 250.0}
    result = judge(tmp_path, arm(), arm(), off_metrics=peaks, on_metrics=peaks)
    check = result["checks"]["7_rollout_peak_hbm"]
    assert not check["pass"] and "no p95 of them" in check["error"] and result["state"] == "FAIL"
    assert (
        judge(tmp_path, arm(), arm(), "--hbm-stat", "peak", off_metrics=peaks, on_metrics=peaks)["state"]
        == "PASS"
    )


def test_a_kl_that_is_not_a_number_fails(tmp_path):
    result = judge(
        tmp_path, arm(), arm(each=lambda n: {"train_rollout_kl": float("nan")} if n == 8 else None)
    )
    assert screen(result, "train_rollout_kl")["status"] == "FAIL" and result["state"] == "FAIL"


def test_a_required_gain_does_not_turn_a_pair_that_needs_its_top_up_into_a_fail(tmp_path):
    backlog = arm(each=lambda n: {"rollout_s": 0.2} if 1 <= n <= 8 else None)  # steady steps 9-11 only
    sweep = sweep_verdict(tmp_path, ("incremental", "GAIN_CONFIRMED"))
    result = judge(tmp_path, backlog, backlog, "--require-rollout-gain", "--sweep-verdict", sweep)
    assert result["state"] == "NEEDS_TOPUP" and result["failed_checks"] == []


def test_a_traceback_in_the_aklr_off_arms_log_fails_too(tmp_path):
    out = tmp_path / "g3"
    out.mkdir()
    (out / "off.json").write_text(json.dumps(run_json(arm())))
    (out / "on.json").write_text(json.dumps(run_json(arm())))
    (tmp_path / "g3_aklr_off.log").write_text(
        "\n".join(engine_lines() + ["Traceback (most recent call last):", "RuntimeError: HIP out of memory"])
        + "\n"
    )
    (tmp_path / "g3_aklr_on.log").write_text("\n".join(engine_lines() + aklr_on_lines(12)) + "\n")
    args = g3_verdict.build_parser().parse_args(
        ["--logs", str(tmp_path), "--out", str(out), "--off-id", "off", "--on-id", "on"]
    )
    result = g3_verdict.verdict(args)
    assert not result["checks"]["3_weight_epochs_and_no_traceback"]["pass"] and result["state"] == "FAIL"


def test_a_sweep_verdict_that_still_wants_its_retest_confirms_no_gain(tmp_path):
    """Written by gates/sweep_verdict.py itself: one point gained, another is across zero, so the verdict asks for
    its re-test (pass false, needs_retest true, not blocking). Read by its comparisons alone it looked like a
    gain; a train_bound pair that requires the gain then passed."""
    raw = sweep_raw(
        {
            "decode_bs32": {"incremental": SERIES["GAIN_CONFIRMED"]},
            "decode_bs1": {"incremental": [0.3, 5.5, 1.0, 5.2]},
        },
        ["incremental"],
        segments=1,
    )
    pending = write_sweep_verdict(tmp_path, raw)
    written = json.loads(Path(pending).read_text())
    assert (written["outcome"], written["pass"], written["needs_retest"], written["blocking"]) == (
        "retest",
        False,
        True,
        False,
    )
    train_bound = arm(each=never_waits_full)
    result = judge(tmp_path, train_bound, train_bound, "--require-rollout-gain", "--sweep-verdict", pending)
    gain = result["checks"]["8_rollout_net_gain"]
    assert result["regime"] == "train_bound" and gain["ruler_a"]["state"] == "NOT_FINAL"
    assert not gain["pass"] and gain["state"] == "NOT_JUDGED" and result["state"] == "FAIL"
    # not required either: a ruler that was handed over unfinished fails the gate
    assert judge(tmp_path, train_bound, train_bound, "--sweep-verdict", pending)["state"] == "FAIL"

    # the same file judged to its end: the point is still inconclusive, the gain is not confirmed
    final = write_sweep_verdict(tmp_path, {**raw, "segments": raw["segments"] * 2})
    result = judge(tmp_path, train_bound, train_bound, "--require-rollout-gain", "--sweep-verdict", final)
    gain = result["checks"]["8_rollout_net_gain"]
    assert (
        gain["ruler_a"]["state"] == "INCONCLUSIVE"
        and gain["state"] == "NOT_CONFIRMED"
        and result["state"] == "FAIL"
    )
    assert judge(tmp_path, train_bound, train_bound, "--sweep-verdict", final)["state"] == "PASS"


def test_a_sweep_verdict_that_is_invalid_of_an_a_a_run_or_at_odds_with_itself_is_unreadable(tmp_path):
    def state_of(verdict: dict) -> str:
        path = tmp_path / "v.json"
        path.write_text(json.dumps(verdict))
        return judge(tmp_path, arm(), arm(), "--sweep-verdict", str(path))["checks"]["8_rollout_net_gain"][
            "ruler_a"
        ]["state"]

    good = json.loads(Path(sweep_verdict(tmp_path, ("incremental", "GAIN_CONFIRMED"))).read_text())
    assert state_of(good) == "GAIN_CONFIRMED"
    assert state_of({**good, "outcome": "invalid", "pass": False}) == "UNREADABLE"
    assert state_of({**good, "outcome": "aa_only", "pass": False}) == "UNREADABLE"
    assert state_of({**good, "pass": False}) == "UNREADABLE"  # the outcome says pass
    assert state_of({**good, "needs_retest": True}) == "UNREADABLE"
    assert (
        state_of({k: v for k, v in good.items() if k != "outcome"}) == "UNREADABLE"
    )  # the file of an older gate
    inconclusive = json.loads(Path(sweep_verdict(tmp_path, ("incremental", "INCONCLUSIVE"))).read_text())
    assert state_of(inconclusive) == "INCONCLUSIVE"
    assert (
        state_of({**inconclusive, "outcome": "pass", "pass": True}) == "UNREADABLE"
    )  # a pass with a point open
    # a waiver is a decision about an inconclusive result, not a gain
    assert state_of({**inconclusive, "waived": True, "final": "waived"}) == "INCONCLUSIVE"


def test_a_kl_that_doubled_at_steps_7_to_11_fails_however_many_steps_follow(tmp_path):
    off = arm(18)
    twelve = judge(tmp_path, off[:12], arm(12, each=kl_bump))
    assert screen(twelve, "train_rollout_kl")["second_half_over_first_half"]["on"] == 2.0
    assert twelve["state"] == "FAIL"
    eighteen = judge(tmp_path, off, arm(18, each=kl_bump), steps=18)
    kl = screen(eighteen, "train_rollout_kl")
    assert kl["second_half_over_first_half"]["first_half_steps"] == [3, 4, 5, 6]
    assert kl["second_half_over_first_half"]["second_half_steps"] == [7, 8, 9, 10, 11]
    assert kl["second_half_over_first_half"]["on"] == 2.0 and "second_half_over_first_half" in kl["failed"]
    assert kl["later_steps_over_first_half"] == {
        "on": 1.0,
        "off": 1.0,
        "later_steps": [12, 13, 14, 15, 16, 17],
        "status": "CHECKED",
    }
    assert eighteen["state"] == "FAIL"


def test_a_kl_that_drifts_only_after_step_11_fails_on_the_later_steps(tmp_path):
    late = arm(18, each=lambda n: {"train_rollout_kl": 0.00017 if n >= 12 else 0.0001})
    kl = screen(judge(tmp_path, arm(18), late, steps=18), "train_rollout_kl")
    assert kl["second_half_over_first_half"]["on"] == 1.0 and kl["failed"] == ["later_steps_over_first_half"]


def test_the_top_up_cannot_be_made_larger_than_six_steps_or_an_arm_longer_than_eighteen(tmp_path):
    for flags in (("--max-steps", "24"), ("--topup-steps", "12")):
        with pytest.raises(SystemExit, match="at most 6 steps"):
            judge(tmp_path, arm(), arm(), *flags)


def test_the_pass_written_by_the_rule_before_is_not_read_as_a_gain(tmp_path):
    """The file the smoke test of 2026-12-17 left: outcome pass, pass true, needs_retest false, both comparisons
    GAIN_CONFIRMED, and five of its points INCONCLUSIVE. It has no verdict_version."""
    old = json.loads(OLD_VERDICT.read_text())
    assert (old["outcome"], old["pass"], old["needs_retest"]) == (
        "pass",
        True,
        False,
    ) and "verdict_version" not in old
    assert sum(p["state"] == "INCONCLUSIVE" for c in old["comparisons"] for p in c["points"].values()) == 5
    ruler = g3_verdict.ruler_a(str(OLD_VERDICT))
    assert ruler["state"] == "UNREADABLE" and "verdict_version" in ruler["error"]
    train_bound = arm(each=never_waits_full)
    result = judge(
        tmp_path, train_bound, train_bound, "--require-rollout-gain", "--sweep-verdict", str(OLD_VERDICT)
    )
    assert (
        result["regime"] == "train_bound"
        and not result["checks"]["8_rollout_net_gain"]["pass"]
        and result["state"] == "FAIL"
    )


def test_a_pass_is_checked_against_the_points_the_file_itself_holds(tmp_path):
    def state_of(verdict: dict) -> tuple[str, str]:
        path = tmp_path / "v.json"
        path.write_text(json.dumps(verdict))
        ruler = g3_verdict.ruler_a(str(path))
        return ruler["state"], ruler.get("error", "")

    good = json.loads(
        Path(
            sweep_verdict(tmp_path, ("incremental", "GAIN_CONFIRMED"), ("global", "GAIN_CONFIRMED"))
        ).read_text()
    )
    assert state_of(good)[0] == "GAIN_CONFIRMED"
    # the old file's shape under the new version number: a point open, and every summary field saying pass
    opened = json.loads(json.dumps(good))
    opened["comparisons"][1]["points"]["decode_bs32"]["state"] = "INCONCLUSIVE"
    state, error = state_of(opened)
    assert state == "UNREADABLE" and "overall is not what its points say" in error
    opened["comparisons"][1]["overall"] = "INCONCLUSIVE"
    state, error = state_of(opened)
    assert state == "UNREADABLE" and "unresolved_points are not the INCONCLUSIVE points" in error
    for missing in ("verdict_version", "unresolved_points", "gate_grade", "outcome"):
        assert state_of({k: v for k, v in good.items() if k != missing})[0] == "UNREADABLE", missing
    assert state_of({**good, "verdict_version": 1})[0] == "UNREADABLE"
    no_points = json.loads(json.dumps(good))
    no_points["comparisons"][0]["points"] = {}
    assert state_of(no_points)[0] == "UNREADABLE"
    # judged with another re-test count than the gate's: for analysis, not for this gate
    assert state_of({**good, "gate_grade": False, "max_retests": 0})[0] == "UNREADABLE"


# ------------------------------------------------------------------ eighteen steps an arm, asked for or run


def test_an_arm_of_eighteen_steps_is_judged_and_one_of_nineteen_is_not(tmp_path):
    assert judge(tmp_path, arm(18), arm(18), steps=18)["state"] == "PASS"
    for steps in (19, 20, 0):
        with pytest.raises(SystemExit, match="at most 18 in all"):
            judge(tmp_path, arm(max(steps, 1)), arm(max(steps, 1)), steps=steps)
    # asked for twelve, and the logs hold nineteen: what was run is over the cap
    result = judge(tmp_path, arm(19), arm(19), steps=12)
    finished = result["checks"]["1_both_runs_finished"]
    assert (
        not finished["pass"]
        and finished["steps_parsed"] == {"off": 19, "on": 19}
        and finished["max_steps_an_arm"] == 18
    )
    assert result["state"] == "FAIL"


# ------------------------------------------------------------------ train_bound is shown by the buffer, not by short waits


def test_short_waits_now_and_then_do_not_make_an_arm_train_bound_or_let_ruler_a_judge_alone(tmp_path):
    """The buffer is empty throughout; at steps 3, 4, 6, 8 and 10 the wait was 0.2 s, at the others 30 s. Counted
    as "more steps without a wait than with one" the arm was train_bound and ruler A alone confirmed a gain,
    with E2E tok/GPU/s down and the exposed wait up."""

    def now_and_then(n):
        return {"rollout_s": 0.2, "queue_size": 0} if n in (3, 4, 6, 8, 10) else {"queue_size": 0}

    on = arm(each=lambda n: {**now_and_then(n), "step_time_s": 96.0} if n else None)
    off = arm(each=lambda n: {"rollout_s": 10.0} if n else None)
    confirmed = sweep_verdict(tmp_path, ("incremental", "GAIN_CONFIRMED"))
    result = judge(tmp_path, off, on, "--sweep-verdict", confirmed, "--require-rollout-gain")
    steady = result["checks"]["5_steady_state"]
    assert (
        steady["arms"]["on"]["queue_full_steps"] == [] and steady["arms"]["on"]["regime"] == "rollout_bound"
    )
    assert result["regime"] == "rollout_bound"
    gain = result["checks"]["8_rollout_net_gain"]
    assert (
        gain["e2e_delta_pct"] < 0
        and gain["exposed_rollout_wait_s"]["on"] > gain["exposed_rollout_wait_s"]["off"]
    )
    assert gain["state"] == "NOT_CONFIRMED" and not gain["pass"] and result["state"] == "FAIL"


def test_steps_seen_full_stay_train_bound_though_the_arm_waits_at_its_end(tmp_path):
    """Steps 1-9 did not wait and found the buffer full; steps 10-11 waited. The wait at the end does not make the
    nine steps before it a cold-start backlog."""
    full_then_waits = arm(each=lambda n: {"rollout_s": 0.002, "queue_size": 16} if 1 <= n <= 9 else None)
    info = g3_verdict.classify_arm(full_then_waits, skip=3)
    assert info["backlog_steps"] == [] and info["legal_steady_steps"] == list(range(3, 12))
    assert [info["classes"][str(n)] for n in (3, 9, 10, 11)] == [
        "train_bound",
        "train_bound",
        "rollout_bound",
        "rollout_bound",
    ]
    assert g3_verdict.arm_regime(info["classes"], info["legal_steady_steps"]) == "mixed"
    result = judge(tmp_path, full_then_waits, full_then_waits)
    assert (result["state"], result["regime"]) == ("PASS", "mixed")


def test_the_kl_trend_does_not_move_with_skip_first(tmp_path):
    on = arm(each=kl_step_up)
    for skip in ("3", "4", "5"):
        kl = screen(judge(tmp_path, arm(), on, "--skip-first", skip), "train_rollout_kl")
        trend = kl["second_half_over_first_half"]
        assert (trend["first_half_steps"], trend["second_half_steps"]) == ([3, 4, 5, 6], [7, 8, 9, 10, 11])
        assert (
            trend["on"] == 1.5 and "second_half_over_first_half" in kl["failed"] and kl["status"] == "FAIL"
        ), skip


def test_a_run_without_all_of_steps_3_to_11_has_no_kl_trend_and_is_not_passed_on_another_window(tmp_path):
    result = judge(tmp_path, arm(10), arm(10), steps=10)
    kl = screen(result, "train_rollout_kl")
    assert kl["second_half_over_first_half"]["status"].startswith("NOT_CHECKED") and kl["failed"] == [
        "trend_not_checked"
    ]
    assert result["state"] == "FAIL"


# ------------------------------------------------------------------ the gradient of every step, against a reference that is one


def test_a_gradient_spike_before_the_window_fails(tmp_path):
    result = judge(tmp_path, arm(), arm(each=lambda n: {"grad_norm": 10.0} if n == 1 else None))
    grad = screen(result, "grad_norm")
    assert grad["spike_steps"] == [1] and grad["on_max"] == 10.0 and grad["failed"] == ["no_spike"]
    assert result["state"] == "FAIL"


@pytest.mark.parametrize("off_grad", [0.0, float("nan"), None])
def test_an_off_arm_that_is_no_reference_fails_the_gradient_check_instead_of_switching_it_off(
    tmp_path, off_grad
):
    result = judge(tmp_path, arm(grad_norm=off_grad), arm(grad_norm=8.0))
    grad = screen(result, "grad_norm")
    assert (
        grad["status"] == "FAIL" and grad["failed"] == ["reference_unavailable"] and result["state"] == "FAIL"
    )


# ------------------------------------------------------------------ fields that are logged and wrong are not "not instrumented"


def test_generation_side_fields_that_do_not_add_up_confirm_nothing(tmp_path):
    """A window of 5 s with a 4 s pause and 3 s idle: -2 s of generation. Treated as not instrumented, the degrade
    to ruler A confirmed the gain."""
    broken = lambda n: {
        "gen_output_tokens": 1e6,
        "gen_paused_weight_sync_s": 4.0,
        "gen_queue_full_idle_s": 3.0,  # noqa: E731
        "gen_wall_s": 5.0,
    }
    on = arm(each=lambda n: {**broken(n), "step_time_s": 90.0, "rollout_s": 20.0} if n else None)
    confirmed = sweep_verdict(tmp_path, ("incremental", "GAIN_CONFIRMED"))
    result = judge(
        tmp_path,
        arm(each=lambda n: instrumented(1e6)(n) if n else None),
        on,
        "--sweep-verdict",
        confirmed,
        "--require-rollout-gain",
    )
    gain = result["checks"]["8_rollout_net_gain"]
    assert result["rollout_active_tok_per_gpu_s"]["on"]["status"] == "INVALID"
    assert (gain["rollout_active_status"], gain["state"], gain["pass"]) == (
        "INVALID",
        "INVALID_INSTRUMENTATION",
        False,
    )
    assert "not less than the window" in gain["basis"] and result["state"] == "FAIL"
    # not required either: data that is there and wrong fails the check
    assert judge(tmp_path, arm(), on, "--sweep-verdict", confirmed)["state"] == "FAIL"


def test_a_negative_count_or_a_baseline_without_throughput_is_invalid():
    rows = [
        {
            "step": n,
            "step_time_s": 90.0,
            "gen_output_tokens": 1e6,
            "gen_paused_weight_sync_s": 3.0,
            "gen_queue_full_idle_s": 0.0,
        }
        for n in range(5, 8)
    ]
    assert log_parser.rollout_active(rows, [5, 6, 7])["status"] == "MEASURED"
    assert (
        log_parser.rollout_active([{**r, "gen_output_tokens": -5.0} for r in rows], [5, 6, 7])["status"]
        == "INVALID"
    )
    assert (
        log_parser.rollout_active([{**r, "gen_paused_weight_sync_s": -1.0} for r in rows], [5, 6, 7])[
            "status"
        ]
        == "INVALID"
    )
    args = g3_verdict.build_parser().parse_args(
        ["--logs", ".", "--out", ".", "--off-id", "off", "--on-id", "on"]
    )
    measured = log_parser.rollout_active(rows, [5, 6, 7])
    idle_baseline = log_parser.rollout_active([{**r, "gen_output_tokens": 0.0} for r in rows], [5, 6, 7])
    assert idle_baseline["status"] == "MEASURED" and idle_baseline["value"] == 0
    steady = {"on": {"rollout_wait_s": 20.0}, "off": {"rollout_wait_s": 30.0}}
    gain = g3_verdict.rollout_net_gain(
        "rollout_bound",
        {"on": measured, "off": idle_baseline},
        steady,
        {"delta_pct": 2.0},
        {"state": "GAIN_CONFIRMED"},
        args,
    )
    assert gain["state"] == "INVALID_INSTRUMENTATION" and not gain["pass"] and "no baseline" in gain["basis"]


def test_ruler_a_is_the_gates_own_verdict_or_it_is_an_analysis(tmp_path):
    def state_of(verdict: dict) -> str:
        path = tmp_path / "v.json"
        path.write_text(json.dumps(verdict))
        return g3_verdict.ruler_a(str(path))["state"]

    good = json.loads(Path(sweep_verdict(tmp_path, ("incremental", "GAIN_CONFIRMED"))).read_text())
    assert state_of(good) == "GAIN_CONFIRMED"
    assert state_of({**good, "retests_done": 2}) == "UNREADABLE"  # measured on after the one re-test
    assert state_of({**good, "calibration_protocol_id": "another"}) == "UNREADABLE"
    assert state_of({**good, "protocol_mismatch_allowed": True}) == "UNREADABLE"
    assert state_of({**good, "outcome": "analysis_only", "pass": False}) == "UNREADABLE"
    assert state_of({k: v for k, v in good.items() if k != "retests_done"}) == "UNREADABLE"
    # written by gates/sweep_verdict.py itself from a file with two re-tests in it
    from rl_e2e.gates import sweep_verdict as ruler

    raw = sweep_raw(
        {"decode_bs32": {"incremental": SERIES["GAIN_CONFIRMED"] + [3.0, 3.1, 3.0]}}, ["incremental"]
    )
    raw["segments"] = [
        {"first_round": 0, "rounds": 3},
        {"first_round": 3, "rounds": 2},
        {"first_round": 5, "rounds": 2},
    ]
    calibration = {
        "calibration_version": 1,
        "protocol_id": "p" * 16,
        "floor_pct": 0.5,
        "points": {"decode_bs32": {"sigma_pair_pct": 0.8}},
    }
    twice = ruler.judge(raw, calibration)
    assert (
        twice["outcome"] == "analysis_only"
        and twice["analysis"]["outcome"] == "pass"
        and state_of(twice) == "UNREADABLE"
    )
