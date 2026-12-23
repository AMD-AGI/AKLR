# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""run_track_b.py's two commands end to end on the stand-ins (track_b_runs.py): the daily job, planned and run, one
that fails, one with the evidence run, and the long run. A pair is shortened to the 12 steps of its recorded logs."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from rl_e2e import run_track_b as tb

from tests.benchmarks.rl_e2e.track_b_runs import (
    ALL,
    GEMM_KERNEL,
    GEMM_SCHEMA,
    HERE,
    KERNEL_REF,
    PIDS,
    PROBLEMS,
    ROOT,
    engine_log,
    make_plan,
    stand_ins,
)

ARMS = ("off", "on")


def told(out: Path, name: str) -> dict:
    """What the Miles runner was started with."""
    return json.loads((out / f"stub_env_{name}.json").read_text())


def make_checkout(path: Path) -> Path:
    """An AKLR checkout with the GEMM schema the recipe registers, qualified."""
    schema = path / GEMM_SCHEMA
    schema.parent.mkdir(parents=True)
    axes = {
        "m": {"type": "var"},
        "n": {"type": "const", "value": 2048},
        "k": {"type": "const", "value": 4096},
    }
    schema.write_text(json.dumps({"contract_id": "gemm@1.0", "name": "gemm_n2048_k4096", "kernel": GEMM_KERNEL, "axes": axes,
                                  "workloads": [{"axes": {"m": m}, "accuracy": "passed", "speedup": 1.5} for m in (1, 2, 4, 8)]}))  # fmt: skip
    (path / "aklr" / "__init__.py").write_text("")
    return path


@pytest.fixture(scope="module")
def daily(tmp_path_factory):
    """The daily job as a schedule starts it, planned first."""
    tmp_path = tmp_path_factory.mktemp("daily")
    checkout = tmp_path / "aklr"
    with pytest.MonkeyPatch.context() as patch:
        args = stand_ins(tmp_path, patch, on_log=engine_log(ALL))
        plan = make_plan(tmp_path / "plan", "--trigger", "schedule")
        (tmp_path / "gpu_util.log").write_text("1797411000 60.0 60 60\n1797413000 70.0 70 70\n")
        rc = tb.main(["run", *args, "--aklr-root", str(make_checkout(checkout)), "--stages", "sweep,e2e", "--plan",
                      str(tmp_path / "plan" / plan["plan"]), "--gpu-util-log", str(tmp_path / "gpu_util.log")])  # fmt: skip
    summary = json.loads((tmp_path / "out" / "track_b_summary.json").read_text())
    return SimpleNamespace(rc=rc, summary=summary, out=tmp_path / "out", plan=plan)


def test_the_daily_job_passes_and_is_a_gain_card_under_its_plans_key(daily):
    summary = daily.summary
    assert (daily.rc, summary["verdict"], summary["reasons"]) == (0, tb.PASS, [])
    assert summary["run_key"] == daily.plan["run_key"] and summary["publishable"] is True
    assert {name: stage["state"] for name, stage in summary["stages"].items()} == {
        "sweep": tb.PASS,
        "e2e": tb.PASS,
    }
    assert summary["windows"]["sweep"][1] <= summary["windows"]["e2e"][0]
    assert summary["served"]["state"] == "SERVED" and summary["table_b"] is None
    assert (summary["table_a"]["from"], summary["table_a"]["contracts"][0]["kernels"]) == (
        "track_b_aklr_on",
        [KERNEL_REF],
    )
    assert summary["gpu_util"]["by_stage"]["e2e_off"]["mean_pct"] == 60.0
    assert summary["fingerprint"]["failed_legs"] == [] and not (daily.out / "triage_ticket.md").exists()


def test_the_sweep_is_a_round_a_card_with_the_order_alternating_over_the_cards(daily):
    raw = json.loads(Path(daily.summary["stages"]["sweep"]["raw"]).read_text())
    assert [(r["round"], r["gpu"]) for r in raw["rounds"]] == [(card, card) for card in range(8)]
    assert sum(r["order"][0] == "off" for r in raw["rounds"]) == 4
    assert daily.summary["stages"]["sweep"]["board"]["state"] == "INCONCLUSIVE"
    assert (
        daily.summary["stages"]["e2e"]["g3"]["checks"]["8_rollout_net_gain"]["ruler_a"]["state"]
        == "INCONCLUSIVE"
    )


def test_the_two_arms_differ_in_aklr_alone(daily):
    off, on = (told(daily.out, f"track_b_aklr_{arm}") for arm in ARMS)
    differing = {k for k in off.keys() | on.keys() if off.get(k) != on.get(k)} - {"_"}
    assert differing == {"AKLR_ENABLE", "AKLR_SRC", "AKLR_TRACE", "AKLR_AITER_PLUGIN", "RUN_NAME", "EXTRA_MILES_ARGS", "RL_EVAL_SCORES_FILE"}  # fmt: skip
    assert (on["AKLR_ENABLE"], on["AKLR_TRACE"], on["AKLR_AITER_PLUGIN"]) == ("1", "op", "1")
    assert off["EXTRA_MILES_ARGS"].replace("aklr_off", "aklr_on") == on["EXTRA_MILES_ARGS"]
    configs = [
        yaml.safe_load((daily.out / "e2e" / f"eval_config_track_b_aklr_{arm}.yaml").read_text())
        for arm in ARMS
    ]
    assert configs[0] == configs[1]


def test_an_arm_is_evaluated_once_after_its_last_step_and_its_first_weights_are_compared(daily):
    args = told(daily.out, "track_b_aklr_on")["EXTRA_MILES_ARGS"].split()
    assert args[:2] == ["--eval-interval", "12"]
    assert {"--skip-eval-before-train", "--check-weight-update-equal"} <= set(args)
    scored = daily.summary["stages"]["e2e"]["arms"]["on"]["fixed_eval"]
    assert scored["scores"] == {
        "11": {"math500_100": {"n": 20, "correct": 15, "no_reward": 0, "accuracy": 0.75}}
    }


def test_g3_holds_the_pair_to_every_mechanism_the_eval_and_the_last_steps(daily):
    checks = daily.summary["stages"]["e2e"]["g3"]["checks"]
    assert all(checks[name]["pass"] for name in ("3_weight_epochs_and_no_traceback", "7_rollout_peak_hbm", "9_weight_update_equal",
                                                 "10_r3_route_guard", "11_final_eval", "12_tail_window"))  # fmt: skip
    assert checks["3_weight_epochs_and_no_traceback"]["expected_epochs"] == 13
    assert daily.summary["served"]["weight_epochs"]["schedulers"].keys() == {
        f"scheduler pid={pid}" for pid in PIDS
    }
    # each arm's memory is its own window's: the AKLR-on arm's peak is 8 GiB higher, the level held is not
    hbm = checks["7_rollout_peak_hbm"]
    assert hbm["peak_gib"]["on"] - hbm["peak_gib"]["off"] > 4.0 > hbm["on_minus_off_gib"]


def test_a_run_json_says_the_data_order_miles_took(daily):
    run = json.loads(Path(daily.summary["stages"]["e2e"]["run_json"]["on"]).read_text())
    assert (run["config"]["rollout_shuffle"], run["config"]["rollout_seed"], len(run["per_step"])) == (
        True,
        42,
        12,
    )


def test_a_pair_that_breaks_its_mechanisms_and_evaluates_worse_is_red_with_a_ticket(
    tmp_path, monkeypatch, checkout
):
    args = stand_ins(
        tmp_path,
        monkeypatch,
        on_log=engine_log(ALL),
        scores={"off": [1] * 18 + [0] * 2, "on": [1] * 6 + [0] * 14},
    )
    monkeypatch.setenv(
        "STUB_WEIGHT_EPOCHS", ",".join(str(n) for n in range(1, 13))
    )  # the last sync is missing
    monkeypatch.setenv("STUB_MOE_BLOCK", "served")
    assert tb.main(["run", *args, "--aklr-root", checkout]) == 1
    summary = json.loads((tmp_path / "out" / "track_b_summary.json").read_text())
    failed = ["3_weight_epochs_and_no_traceback", "10_r3_route_guard", "11_final_eval"]
    assert summary["verdict"] == tb.FAIL and sorted(
        summary["stages"]["e2e"]["g3"]["failed_checks"]
    ) == sorted(failed)
    assert any("engine guard" in reason for reason in summary["reasons"])
    prints = summary["fingerprint"]
    assert "e2e:3_weight_epochs_and_no_traceback" in prints["weight_update_errors"]
    assert len(prints["weight_update_errors"]) == 5 and any(
        "MoE block" in error for error in prints["hook_errors"]
    )
    assert [metric["metric"] for metric in prints["metrics_out_of_line"]] == ["eval after the last step"]
    assert summary["publishable"] is True  # red, and shown red
    assert (
        "no commit was ranked" in (tmp_path / "out" / "triage_ticket.md").read_text()
    )  # the checkout has no history


def test_a_retest_with_the_evidence_run_gives_table_b_and_is_not_published(tmp_path, monkeypatch, checkout):
    args = stand_ins(tmp_path, monkeypatch, on_log=engine_log(ALL))
    measured = tmp_path / "schemas"
    measured.mkdir()
    assert tb.main(["run", *args, "--aklr-root", checkout, "--stages", "sweep,e2e,evidence", "--measured-dir", str(measured),
                    "--eval-before-train"]) == 0  # fmt: skip
    out = tmp_path / "out"
    summary = json.loads((out / "track_b_summary.json").read_text())
    assert (summary["publish"], summary["publishable"], summary["schemas"]) == (
        False,
        False,
        "AKLR_MEASURED_DIR",
    )
    assert told(out, "track_b_aklr_on")["AKLR_MEASURED_DIR"] == str(measured)
    assert "AKLR_MEASURED_DIR" not in told(out, "track_b_aklr_off")
    assert sorted(summary["stages"]["e2e"]["arms"]["off"]["fixed_eval"]["scores"]) == ["0", "11"]
    assert (
        told(out, tb.EVIDENCE_RUN)["AKLR_TRACE"] == "all"
        and summary["stages"]["evidence"]["state"] == tb.PASS
    )
    table = summary["table_b"]
    assert (table["status"], table["window_in_step"], table["window_step_class"]) == (
        "CAPTURED",
        3,
        "rollout_bound",
    )
    assert [(k["symbol"][:8], k["calls"], k["gpu_ms"], k["share_pct"]) for k in table["kernels"]] == [
        ("Cijk_Ail", 10, 0.4, 44.44), ("fused_mo", 10, 0.3, 33.33), ("gdn_deco", 10, 0.2, 22.22)]  # fmt: skip
    # the timed arm is judged on its own trace; the evidence run's engines are reported beside
    assert summary["served"]["operators_judged_on"] == "track_b_aklr_on"
    assert summary["evidence_served"]["state"] == "SERVED" and summary["table_a"]["from"] == tb.EVIDENCE_RUN


def test_a_job_whose_eval_sets_are_not_the_recipes_is_refused_before_anything_runs(
    tmp_path, monkeypatch, capsys
):
    args = stand_ins(tmp_path, monkeypatch)
    (tmp_path / "eval" / "math500_100.jsonl").write_text("{}\n")
    assert tb.main(["run", *args, "--aklr-root", "/a"]) == 64
    assert "does not hold fixed_eval_test" in capsys.readouterr().err
    assert not (tmp_path / "local").exists() and not (tmp_path / "out" / "track_b_summary.json").exists()


@pytest.mark.parametrize("arm", ARMS)
def test_a_long_run_leaves_the_record_its_verdict_is_made_of(tmp_path, monkeypatch, checkout, arm):
    args = stand_ins(tmp_path, monkeypatch, on_log=engine_log(ALL))
    plan = make_plan(tmp_path / "plan", "--track", "convergence", "--arm", arm, "--seed", "1234")
    assert tb.main(["convergence", *args, "--aklr-root", checkout, "--arm", arm, "--seed", "1234",
                    "--plan", str(tmp_path / "plan" / plan["plan"])]) == 0  # fmt: skip
    record = json.loads((tmp_path / "out" / "l4" / "convergence_run.json").read_text())
    assert (record["run_key"], record["arm"], record["steps_wanted"], record["rc"]) == (
        plan["run_key"],
        arm,
        12,
        0,
    )
    assert record["aklr_sha"] == ("c" * 40 if arm == "on" else None)
    assert record["inputs"]["model_weights_rev"] == plan["made"]["run_key_parts"]["model_weights_rev"]
    assert record["inputs"]["dataset_sha256"] == plan["made"]["run_key_parts"]["dataset_sha"]
    assert (record["inputs"]["rollout_shuffle"], record["inputs"]["rollout_seed"]) == (True, 42)
    assert record["eval"]["scores"].keys() == {"0", "11"} and record["eval"]["problems"] == sum(
        PROBLEMS.values()
    )
    assert record["log_scan"] == {"oom_lines": 0, "not_finite_metrics": 0}
    assert len(json.loads(Path(record["run_json"]).read_text())["per_step"]) == 12
    assert told(tmp_path / "out", f"l4_aklr_{arm}_seed1234")["AKLR_ENABLE"] == ("1" if arm == "on" else "0")


def test_a_long_run_ended_by_the_jobs_limit_still_leaves_its_record(tmp_path, monkeypatch, checkout):
    args = stand_ins(tmp_path, monkeypatch)
    monkeypatch.setenv("STUB_HANG", "1")
    start = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; from rl_e2e import run_track_b as tb;"
             "tb.MILES_RUNNER = Path(sys.argv[2]); sys.exit(tb.main(sys.argv[3:]))")  # fmt: skip
    job = subprocess.Popen(
        [sys.executable, "-c", start, str(ROOT.parent), str(HERE / "fakes" / "miles_runner_stub.sh"), "convergence", *args,
         "--aklr-root", checkout, "--arm", "off", "--seed", "1234"], start_new_session=True)  # fmt: skip
    log = tmp_path / "out" / "l4_aklr_off_seed1234.log"
    deadline = time.time() + 60
    while not (log.is_file() and "perf 11" in log.read_text()) and time.time() < deadline:
        time.sleep(0.1)
    os.killpg(job.pid, signal.SIGTERM)  # as `timeout` ends a command: the whole group
    assert job.wait(timeout=60) == 1
    record = json.loads((tmp_path / "out" / "l4" / "convergence_run.json").read_text())
    assert record["rc"] == -signal.SIGTERM and Path(record["run_json"]).is_file()
