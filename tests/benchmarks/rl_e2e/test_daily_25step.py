# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The daily job as ONE job of two stages, a sweep and then a 25-step Fully-Async pair (rl_e2e/run_track_b.py, the
recipe's track_b.e2e): what the committed recipe asks for, what the planner keys the job on, what each arm is
started with, what G3 and the engine guard are told to hold the pair to (the weight epochs, Miles's weight-update
check, the routing-replay guard, the eval after the last step, the last steps' window), and what is published of
it. On a CPU: the whole job goes through tests/benchmarks/rl_e2e/fakes (tests/benchmarks/rl_e2e/track_b_runs.py), with the pair shortened
to the 12 steps of the 2026-12-16 G3 pair's logs and a made-up eval set; G3 alone is run on made-up pairs
(tests/benchmarks/rl_e2e/g3_runs.py), 25 steps an arm where the length matters.

    python3 -m pytest tests/benchmarks/rl_e2e/test_daily_25step.py -q
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"
from rl_e2e import plan as planner
from rl_e2e import report, smoke_verdict
from rl_e2e import run_track_b as tb
from rl_e2e.gates import g3_verdict
from rl_e2e.gates import verify_target_served as vts

from tests.benchmarks.rl_e2e import g3_runs as g3t
from tests.benchmarks.rl_e2e import track_b_runs as tt

CONFIG = ROOT / "recipes" / "rl_e2e.yaml"
MODEL = "qwen35-35b-a3b"
DAILY_EVAL = "recipes/eval_sets/fixed_eval_math500_v2.json"
DAILY_EVAL_SHA256 = "98fed2d04cc04016f6beed1ed1c47fd9ee9a8b30dc6d2128d5c9b97f3c539912"


# ------------------------------------------------------------------ what the committed recipe asks for


def test_the_committed_recipe_makes_the_daily_job_a_sweep_and_a_25_step_pair_evaluated_after_its_last_step():
    """The stand-in runs below shorten the pair to the fixture's 12 steps; this is what a daily job really runs."""
    assert (
        tb.DAILY_STAGES == ("sweep", "e2e")
        and set(tb.DAILY_STAGES) < set(tb.STAGES)
        and "evidence" in tb.STAGES
    )
    model = tb.group_of(tb.load_config(CONFIG), MODEL)
    pair = model["track_b"]["e2e"]
    assert (pair["steps"], pair["skip_first"], pair["min_steady_steps"]) == (25, 4, 15)
    assert pair["aklr_trace"] == "op"  # the timed arm's own trace: expect_served and table A are made of it
    assert (pair["expect_weight_epochs"], pair["check_weight_update_equal"], pair["r3_guard"]) == (
        True,
        True,
        True,
    )
    scored = pair["eval"]
    assert (
        scored["enabled"] is True
        and scored["interval"] == pair["steps"]
        and scored["skip_eval_before_train"] is True
    )
    assert (
        scored["temperature"],
        scored["n_samples_per_prompt"],
        scored["max_response_len"],
        scored["delta"],
    ) == (0.0, 1, 8192, 0.05)
    assert scored["sets"] == DAILY_EVAL
    manifest = json.loads((ROOT / DAILY_EVAL).read_text())
    assert (manifest["name"], manifest["problems"], manifest["sha256"]) == (
        "fixed_eval_math500_v2",
        100,
        DAILY_EVAL_SHA256,
    )
    assert [(s["name"], s["problems"]) for s in manifest["sets"]] == [("math500_100", 100)]
    assert pair["tail_window"] == {"steps": 10, "reward_delta": 0.05, "kl_loss_ratio": 1.5}
    assert (
        pair["tail_window"]["steps"] <= pair["steps"] - pair["skip_first"]
    )  # the window holds steady steps only
    # the long run is on demand, and still scored on the set its golden baseline was scored on
    long_run = model["convergence"]
    assert long_run["trigger"] == "on_demand" and (long_run["steps"], long_run["eval"]["interval"]) == (
        50,
        25,
    )
    assert long_run["eval"]["sets"] == "recipes/eval_sets/fixed_eval_v1.json"
    v1 = json.loads((ROOT / long_run["eval"]["sets"]).read_text())
    assert [s["name"] for s in v1["sets"]] == ["math500_100", "aime2024"] and v1["sets"][0] == manifest[
        "sets"
    ][0]


# ------------------------------------------------------------------ the planner


def test_the_problems_the_pair_is_scored_on_are_part_of_the_daily_run_key(tmp_path):
    first = tt.make_plan(tmp_path)
    plan = json.loads((tmp_path / "plan_0" / tt.group(first)["plan"]).read_text())
    assert plan["recipe"]["eval_sets_sha256"] == DAILY_EVAL_SHA256
    tt.publish(tmp_path, first)
    repo = tt.copied_recipes(tmp_path)
    where = {"--config": str(repo / "recipes" / "rl_e2e.yaml"), "--repo": str(repo)}
    assert tt.group(tt.make_plan(tmp_path, **where))["status"] == "skipped"
    # the same manifest file with other problems in it: another digest, another measurement
    manifest = json.loads((repo / DAILY_EVAL).read_text())
    manifest["sha256"] = "0" * 64
    (repo / DAILY_EVAL).write_text(json.dumps(manifest))
    changed = tt.group(tt.make_plan(tmp_path, **where))
    assert (
        changed["status"] == "planned"
        and changed["why"] == "the run key changed"
        and changed["run_key"] != tt.group(first)["run_key"]
    )
    # a pair without its eval is another measurement too
    (repo / DAILY_EVAL).write_text((ROOT / DAILY_EVAL).read_text())
    config = yaml.safe_load((repo / "recipes" / "rl_e2e.yaml").read_text())
    config["models"][MODEL]["track_b"]["e2e"]["eval"]["enabled"] = False
    (repo / "recipes" / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    assert tt.group(tt.make_plan(tmp_path, **where))["run_key"] not in (
        tt.group(first)["run_key"],
        changed["run_key"],
    )


def test_a_schedule_gets_the_long_run_back_as_on_demand_and_a_call_by_hand_plans_it(tmp_path, monkeypatch):
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    scheduled = tt.make_plan(tmp_path, **{"--track": "convergence", "--trigger": "schedule"})
    item = tt.group(scheduled)
    assert item["status"] == "on-demand" and item["run_key"] is None and "plan" not in item
    assert not list((tmp_path / "plan_0").rglob("plan.json"))  # nothing is planned: no GPU is asked for
    assert output.read_text().splitlines() == ["skipped=true", "matrix=[]"]
    for flags in ({"--trigger": "manual"}, {}):  # by hand, which is also what is meant when nothing is said
        by_hand = tt.group(tt.make_plan(tmp_path, **{"--track": "convergence"} | flags))
        assert by_hand["status"] == "planned" and len(by_hand["run_key"]) == 64
    # the daily job is a schedule's to start
    assert tt.group(tt.make_plan(tmp_path, **{"--trigger": "schedule"}))["status"] == "planned"
    # a long run whose recipe does not say on_demand is planned by a schedule as before
    repo = tt.copied_recipes(tmp_path)
    config = yaml.safe_load((repo / "recipes" / "rl_e2e.yaml").read_text())
    del config["models"][MODEL]["convergence"]["trigger"]
    (repo / "recipes" / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    weekly = tt.make_plan(tmp_path, **{"--track": "convergence", "--trigger": "schedule", "--repo": str(repo),
                                       "--config": str(repo / "recipes" / "rl_e2e.yaml")})  # fmt: skip
    assert tt.group(weekly)["status"] == "planned"


# ------------------------------------------------------------------ before anything runs


def launch(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    """rl_e2e/run_track_b.py run on the committed recipe, with the stand-in runner should it get that far."""
    return subprocess.run(
        [sys.executable, str(ROOT / "run_track_b.py"), "run", "--out", str(tmp_path / "o"), "--local", str(tmp_path / "l"),
         "--aklr-root", "/a", "--aklr-sha", tt.SHA, "--aiter-mode", "stack", "--aiter-sha", "1bba3f6f", "--image-digest", tt.DIGEST,
         "--runner", str(Path(__file__).resolve().parent / "fakes" / "miles_runner_stub.sh"), *args],
        capture_output=True, text=True, timeout=120)  # fmt: skip


def test_a_dry_run_prints_the_daily_plan_of_two_stages_without_an_eval_dir(tmp_path):
    done = launch(tmp_path, "--dry-run")
    assert done.returncode == 0, done.stderr
    plan = json.loads(done.stdout)
    assert plan["meta"]["stages_wanted"] == ["sweep", "e2e"] and plan["evidence"] is None and plan["aa"] == []
    assert len(plan["sweep"]) == 8  # a round a card, the eight cards at once
    pair = plan["e2e"]
    assert (pair["steps"], pair["arms"]) == (25, ["track_b_aklr_off", "track_b_aklr_on"])
    assert pair["eval"] == {"manifest": "fixed_eval_math500_v2", "sha256": DAILY_EVAL_SHA256, "problems": 100, "after_step": 25,
                            "before_training": False, "dir": None}  # fmt: skip
    assert pair["checks"] == {
        "expect_weight_epochs": True,
        "check_weight_update_equal": True,
        "r3_guard": True,
    }
    assert pair["tail_window"] == {"steps": 10, "reward_delta": 0.05, "kl_loss_ratio": 1.5}
    assert not (tmp_path / "o").exists()
    # the evidence run is planned only when it is asked for, and a job without the pair plans no eval
    asked = json.loads(launch(tmp_path, "--dry-run", "--stages", "sweep,e2e,evidence").stdout)
    assert (
        asked["meta"]["stages_wanted"] == ["sweep", "e2e", "evidence"]
        and asked["evidence"]["kineto"]["after_step"] == 2
    )
    assert json.loads(launch(tmp_path, "--dry-run", "--stages", "sweep").stdout)["e2e"] is None


def test_a_job_without_the_eval_sets_files_or_with_another_sets_is_refused_before_anything_runs(tmp_path):
    missing = launch(tmp_path)
    assert missing.returncode == 64 and "--eval-dir is needed" in missing.stderr
    _manifest, made_up = tt.pair_eval_sets(tmp_path)  # 20 made-up problems under the daily set's file name
    for directory in (made_up, tmp_path / "empty", tmp_path / "not_there"):
        (tmp_path / "empty").mkdir(exist_ok=True)
        wrong = launch(tmp_path, "--eval-dir", str(directory))
        assert wrong.returncode == 64 and "does not hold fixed_eval_math500_v2" in wrong.stderr, wrong.stderr
    # not a sweep, not an arm, not even a summary: the job ends before it takes a card
    assert not (tmp_path / "o").exists() and not (tmp_path / "l").exists()


# ------------------------------------------------------------------ the daily job, on the stand-ins


def make_checkout(tmp_path: Path) -> str:
    """An AKLR checkout with the GEMM schema the recipe registers, its four workloads qualified."""
    path = tmp_path / "aklr_checkout" / tt.GEMM_SCHEMA
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "contract_id": "gemm@1.0", "name": "gemm_n2048_k4096", "kernel": tt.GEMM_KERNEL,
        "axes": {"m": {"type": "var"}, "n": {"type": "const", "value": 2048}, "k": {"type": "const", "value": 4096}},
        "workloads": [{"axes": {"m": m}, "accuracy": "passed", "speedup": 1.5} for m in (1, 2, 4, 8)],
    }))  # fmt: skip
    (tmp_path / "aklr_checkout" / "aklr" / "__init__.py").write_text("")
    return str(tmp_path / "aklr_checkout")


@pytest.fixture(scope="module")
def daily(tmp_path_factory):
    """The daily job as a schedule starts it: planned, run with no --stages, published."""
    tmp_path = tmp_path_factory.mktemp("daily")
    assert planner.main(["--commit", tt.SHA, "--gpu-runner", "aklr-gpu", "--image-digest", tt.DIGEST, "--aiter-mode", "stack",
                         "--aiter-sha", "1bba3f6f", "--trigger", "schedule", "--out", str(tmp_path / "plan")]) == 0  # fmt: skip
    plan = tmp_path / "plan" / MODEL / "mi355x-8gpu" / "track_b" / "plan.json"
    rc, summary, out = tt.run_track_b(
        tmp_path, make_checkout(tmp_path), stages=None, on_log=tt.engine_log(tt.ALL), plan=str(plan)
    )
    results, docs = tmp_path / "results", tmp_path / "docs"
    published = report.main(
        [
            "track-b",
            "--run-dir",
            str(out),
            "--results",
            str(results),
            "--docs",
            str(docs),
            "--plan",
            str(plan),
        ]
    )
    manifest = json.loads((results / "manifest.json").read_text()) if published == 0 else None
    return SimpleNamespace(rc=rc, summary=summary, out=out, tmp_path=tmp_path, published=published, results=results, docs=docs,
                           manifest=manifest, g3=(summary["stages"].get("e2e") or {}).get("g3") or {})  # fmt: skip


def test_the_daily_job_runs_the_sweep_then_the_pair_and_no_evidence_run(daily):
    summary = daily.summary
    assert (daily.rc, summary["verdict"], summary["pass"]) == (0, tb.PASS, True), summary["reasons"]
    assert summary["stages_wanted"] == ["sweep", "e2e"] and set(summary["stages"]) == {"sweep", "e2e"}
    assert summary["windows"]["sweep"][1] <= summary["windows"]["e2e"][0]  # one after the other, in one job
    assert {name: stage["state"] for name, stage in summary["stages"].items()} == {
        "sweep": tb.PASS,
        "e2e": tb.PASS,
    }
    assert set(summary["legs"]) == {"sweep", "e2e"}
    # no third run was started, and nothing stands for one
    assert (
        not (daily.out / "stub_env_track_b_aklr_on_evidence.json").exists()
        and not (daily.out / "evidence").exists()
    )
    assert sorted(p.name for p in daily.out.glob("stub_env_*.json")) == [
        "stub_env_track_b_aklr_off.json",
        "stub_env_track_b_aklr_on.json",
    ]
    assert summary["table_b"] is None and summary["evidence_served"] is None
    # what the engines served is the timed arm's own account: table A and the expected operators
    assert summary["table_a"]["from"] == "track_b_aklr_on" and summary["table_a"]["schedulers"] == 4
    assert [c["contract"] for c in summary["table_a"]["contracts"]] == ["gdn_decode@1.0", "gemm@1.0"]
    served = summary["served"]
    assert (
        served["state"] == "SERVED"
        and served["operators_judged_on"] == "track_b_aklr_on" == served["guard_judged_on"]
    )
    assert summary["publishable"] is True and summary["gain_card_blocked"] is False
    assert (
        summary["fingerprint"]["weight_update_errors"] == [] and summary["fingerprint"]["failed_legs"] == []
    )


def test_both_arms_are_started_alike_with_the_eval_after_the_last_step_and_the_weight_update_check(daily):
    env = {
        arm: json.loads((daily.out / f"stub_env_track_b_aklr_{arm}.json").read_text())
        for arm in ("off", "on")
    }
    assert (env["off"]["AKLR_ENABLE"], env["on"]["AKLR_ENABLE"]) == ("0", "1")
    assert (env["off"]["AKLR_TRACE"], env["on"]["AKLR_TRACE"]) == ("plugin", "op")
    for name in (
        "NUM_ROLLOUT",
        "SEED",
        "CHECK_WEIGHT_UPDATE_EQUAL",
        "USE_R3",
        "ROLLOUT_SHUFFLE",
        "ROLLOUT_SEED",
        "RUNTIME_ENV_EXTRA",
    ):
        assert env["off"][name] == env["on"][name], name
    assert (env["on"]["NUM_ROLLOUT"], env["on"]["CHECK_WEIGHT_UPDATE_EQUAL"], env["on"]["USE_R3"]) == (
        "12",
        "1",
        "1",
    )
    assert env["on"]["RUNTIME_ENV_EXTRA"] == "RL_EVAL_SCORES_FILE"
    said = {arm: env[arm]["EXTRA_MILES_ARGS"].split() for arm in ("off", "on")}
    configs = {arm: Path(said[arm][said[arm].index("--eval-config") + 1]) for arm in ("off", "on")}
    for arm in ("off", "on"):
        # the eval once, after the last step (the interval is the pair's length), and not before training
        assert said[arm] == ["--eval-interval", "12", "--eval-config", str(daily.out / "e2e" / f"eval_config_track_b_aklr_{arm}.yaml"),
                             "--custom-eval-rollout-log-function-path", "eval_scores_hook.log_eval_scores", "--skip-eval-before-train"]  # fmt: skip
        assert env[arm]["RL_EVAL_SCORES_FILE"] == str(
            daily.out / "e2e" / f"eval_scores_track_b_aklr_{arm}.jsonl"
        )
        assert str(ROOT / "runners") in env[arm]["EXTRA_PYTHONPATH"].split(
            os.pathsep
        )  # where Miles finds the hook
        command = next(
            line
            for line in (daily.out / f"track_b_aklr_{arm}.log").read_text().splitlines()
            if line.startswith("CMD: ")
        )
        assert (
            "--check-weight-update-equal" in command.split()
            and "--use-rollout-routing-replay" in command.split()
        )
        rows = [json.loads(line) for line in Path(env[arm]["RL_EVAL_SCORES_FILE"]).read_text().splitlines()]
        assert {row["rollout_id"] for row in rows} == {11} and len(
            rows
        ) == tt.EVAL_PROBLEMS  # under the last step's id
        record = daily.summary["stages"]["e2e"]["arms"][arm]["fixed_eval"]
        assert (record["manifest"], record["problems"], record["interval"], record["before_training"]) == (
            "fixed_eval_test",
            20,
            12,
            False,
        )
        assert record["scores"] == {
            "11": {"math500_100": {"n": 20, "correct": 15, "no_reward": 0, "accuracy": 0.75}}
        }
    # the two arms are asked the same problems in the same way: one eval config, written twice
    assert yaml.safe_load(configs["off"].read_text()) == yaml.safe_load(configs["on"].read_text())
    datasets = yaml.safe_load(configs["on"].read_text())["eval"]
    assert [d["name"] for d in datasets["datasets"]] == ["math500_100"] and datasets["defaults"][
        "temperature"
    ] == 0.0


def test_g3_is_told_everything_the_recipe_asks_of_the_pair(daily):
    g3 = daily.g3
    assert g3["state"] == "PASS" and g3["failed_checks"] == []
    said = g3["thresholds"]
    assert (
        said["fixed_length"],
        said["max_steps"],
        said["topup_done"],
        said["steps"],
        said["skip_first"],
    ) == (True, 12, True, 12, 3)
    assert said["min_steady_steps"] == 6 and said["hbm_stat"] == "p95"
    assert (said["expect_weight_epochs"], said["expect_weight_update_equal"], said["expect_r3_guard"]) == (
        13,
        True,
        True,
    )
    assert (
        said["eval_delta"],
        said["tail_window"],
        said["tail_reward_delta"],
        said["tail_kl_loss_ratio"],
    ) == (0.05, 10, 0.05, 1.5)
    assert not any(
        "eval_scores" in name or "delayed" in name for name in said
    )  # where the files are is not a threshold
    checks = g3["checks"]
    assert {"9_weight_update_equal", "10_r3_route_guard", "11_final_eval", "12_tail_window"} <= set(checks)
    epochs = checks["3_weight_epochs_and_no_traceback"]
    assert (epochs["pass"], epochs["expected_epochs"], epochs["last_epoch"], epochs["engines_per_epoch"]) == (
        True,
        13,
        13,
        [4],
    )
    equal = checks["9_weight_update_equal"]
    for arm in ("off", "on"):
        assert {k: equal[arm][k] for k in ("requested", "compares", "unequal_tensors", "pass")} == {
            "requested": True, "compares": 4, "unequal_tensors": 0, "pass": True}  # fmt: skip
    guard = checks["10_r3_route_guard"]
    assert (
        guard["pass"] and guard["select_experts_hooked_in"] == [] and guard["select_experts_routed"] is False
    )
    # the timed arm is traced at op level, which prints no route line: the guard is judged on its op lines
    # the stand-in arm's log is a recorded pair's, which was traced at route level: its block routes fell back
    assert (
        guard["judged_on"] == "route"
        and guard["moe_block_ops_served"] == []
        and guard["scheduler_op_lines"] > 0
    )
    assert guard["moe_block_routes"] == {
        route: {"fallback": ["out_of_contract"]} for route in vts.MOE_BLOCK_ROUTES
    }
    final = checks["11_final_eval"]
    assert (final["pass"], final["state"], final["delta"]) == (True, "WITHIN_TOLERANCE", 0.05)
    assert {k: final["paired"][k] for k in ("problems", "both_right", "on_only", "off_only", "neither", "diff", "mcnemar_p")} == {
        "problems": 20, "both_right": 14, "on_only": 1, "off_only": 1, "neither": 4, "diff": 0.0, "mcnemar_p": 1.0}  # fmt: skip
    assert final["paired"]["ci95"][0] < 0 < final["paired"]["ci95"][1]
    for arm in ("off", "on"):
        found = final["arms"][arm]
        assert (found["correct"], found["problems"], found["steps_trained"], found["rollout_id"]) == (
            15,
            20,
            12,
            11,
        )
        assert found["eval_wall_s"] == 89.0  # what the eval held the arm's engines for, by the arm's own log
    tail = checks["12_tail_window"]
    assert tail["pass"] and tail["failed"] == [] and (tail["steps"], tail["window"]) == ([2, 11], 10)
    assert {name: metric["status"] for name, metric in tail["metrics"].items()} == {
        "reward": "PASS",
        "kl_loss": "PASS",
        "loss": "PASS",
    }
    assert [row["steps"] for row in tail["curve"]] == [[0, 4], [5, 9], [10, 11]] and all(
        row["off"] and row["on"] for row in tail["curve"]
    )


def test_the_one_eval_of_the_daily_pair_is_after_its_last_step_and_delays_no_step(daily):
    g3 = daily.g3
    evals = g3["reported_not_gated"]["evals"]
    assert {arm: [(e["rollout_id"], e["wall_s"]) for e in found] for arm, found in evals.items()} == {
        "off": [(11, 89.0)],
        "on": [(11, 89.0)],
    }
    steady = g3["checks"]["5_steady_state"]
    assert {arm: steady["arms"][arm]["eval_delayed_steps"] for arm in ("off", "on")} == {"off": [], "on": []}
    assert steady["common_legal_steady_steps"] == [
        5,
        6,
        7,
        8,
        9,
        10,
        11,
    ]  # as the G3 pair of 2026-12-16 without an eval


def test_the_run_jsons_carry_each_steps_loss_and_kl_loss_as_the_trainer_logged_them(daily):
    for arm in ("off", "on"):
        run = json.loads(Path(daily.summary["stages"]["e2e"]["run_json"][arm]).read_text())
        assert len(run["per_step"]) == 12 and all(
            row["kl_loss"] > 0 and row["loss"] > 0 for row in run["per_step"]
        )
    first = json.loads(Path(daily.summary["stages"]["e2e"]["run_json"]["off"]).read_text())["per_step"][0]
    logged = next(
        line
        for line in (tt.FIXTURE / "g3_aklr_off.log.txt").read_text().splitlines()
        if " - step 0: {" in line
    )
    assert "'train/loss': 7.362104952335358e-07," in logged and "'train/kl_loss': " in logged
    assert first["loss"] == 7.3621e-07  # the log's own figure, to six digits
    assert first["kl_loss"] == float(
        f"{float(logged.split(chr(39) + 'train/kl_loss' + chr(39) + ': ')[1].split(',')[0].rstrip('}')):.6g}"
    )


def test_the_timed_arms_guard_counts_every_schedulers_weight_epochs_and_holds_the_routing_replay(daily):
    served = daily.summary["served"]
    assert served["startup_guard"] == {"pass": True, "errors": []}
    epochs = served["weight_epochs"]
    assert epochs["expected"] == 13  # the first sync, then one a step
    assert epochs["schedulers"] == {
        f"scheduler pid={pid}": {"logged": 13, "last": 13, "strictly_increasing": True} for pid in tt.PIDS
    }
    assert served["r3_guard"]["pass"] is True and served["r3_guard"]["problems"] == []


# ------------------------------------------------------------------ what is published of the daily job


def test_a_daily_run_is_published_with_table_b_not_run_and_table_a_from_the_timed_arm(daily):
    assert daily.published == 0
    (entry,) = daily.manifest["track_b"]["runs"]
    assert entry["verdict"] == "PASS" and daily.manifest["track_b"]["latest"] == daily.summary["run_id"]
    table_b = entry["table_b"]
    assert (table_b["status"], table_b["sample"], table_b["steady"]) == ("NOT_RUN", None, None)
    assert "low-frequency" in table_b["note"] and "--stages sweep,e2e,evidence" in table_b["note"]
    assert set(table_b) == {"status", "sample", "steady", "note"}  # no kernel of another run stands in
    table_a = entry["table_a"]
    assert table_a["from"] == "track_b_aklr_on" and [c["contract"] for c in table_a["contracts"]] == [
        "gdn_decode@1.0",
        "gemm@1.0",
    ]
    assert entry["fixed_eval"] is None  # the evidence run's eval; the pair's own is e2e.final_eval
    schema = json.loads(report.SCHEMA_FILE.read_text())
    assert report.validate(daily.manifest, schema) == []
    jsonschema = pytest.importorskip("jsonschema")
    assert list(jsonschema.Draft202012Validator(schema).iter_errors(daily.manifest)) == []
    assert report.main(["validate", "--results", str(daily.results)]) == 0
    script = (daily.docs / "data.js").read_text()
    assert json.loads(script.split("window.RL_MANIFEST = ", 1)[1].rstrip().rstrip(";")) == daily.manifest


def test_the_published_entry_carries_the_mechanisms_the_final_eval_and_the_last_steps_window(daily):
    (entry,) = daily.manifest["track_b"]["runs"]
    e2e = entry["e2e"]
    mechanisms = e2e["mechanisms"]
    assert mechanisms["weight_epochs"] == {"pass": True, "expected": 13, "last_epoch": 13, "engines_per_epoch": [4],
                                           "failure_lines": {"on": 0, "off": 0}}  # fmt: skip
    assert mechanisms["weight_update_equal"] == {"pass": True, **{arm: {"requested": True, "compares": 4, "unequal_tensors": 0}
                                                                  for arm in ("off", "on")}}  # fmt: skip
    assert mechanisms["r3_guard"]["pass"] is True and set(mechanisms["r3_guard"]["moe_block_routes"]) == set(
        vts.MOE_BLOCK_ROUTES
    )
    final = e2e["final_eval"]
    assert (final["pass"], final["state"], final["delta"], final["dataset"]) == (
        True,
        "WITHIN_TOLERANCE",
        0.05,
        "all",
    )
    assert (
        final["arms"]["on"]["correct"] == final["arms"]["off"]["correct"] == 15
        and final["arms"]["on"]["eval_wall_s"] == 89.0
    )
    assert (final["paired"]["on_only"], final["paired"]["off_only"], final["paired"]["mcnemar_p"]) == (
        1,
        1,
        1.0,
    )
    assert final["per_problem"] == {"off": tt.SCORES["off"], "on": tt.SCORES["on"]}
    tail = e2e["tail_window"]
    assert (
        tail["pass"]
        and tail["window"] == 10
        and len(tail["curve"]) == 3
        and tail["metrics"]["reward"]["status"] == "PASS"
    )
    assert tail["metrics"]["reward"]["tolerance"] == 0.05 and tail["metrics"]["kl_loss"][
        "ratio"
    ] == pytest.approx(1.019, abs=0.001)
    assert e2e["eval_delayed_steps"] == {"off": [], "on": []} and [
        e["rollout_id"] for e in e2e["evals"]["on"]
    ] == [11]
    assert all(row["kl_loss"] > 0 for arm in ("off", "on") for row in e2e["per_step"][arm])
    served = entry["served"]
    assert served["weight_epochs"]["expected"] == 13 and len(served["weight_epochs"]["schedulers"]) == 4
    assert served["r3_guard"]["pass"] is True and served["startup_guard_pass"] is True
    for arm in ("off", "on"):
        told = entry["pair_eval"][arm]
        assert (told["manifest"], told["problems"], told["interval"], told["before_training"]) == (
            "fixed_eval_test",
            20,
            12,
            False,
        )
        assert told["scores"]["11"]["math500_100"]["correct"] == 15 and set(told) == {
            "manifest", "sha256", "problems", "interval", "before_training", "settings", "scores"}  # fmt: skip
    assert entry["pair_eval"]["on"]["sha256"] == entry["pair_eval"]["off"]["sha256"]
    text = json.dumps(daily.manifest) + "".join(p.read_text() for p in daily.results.rglob("*.json"))
    for private in ("/tmp/", "/shared_nfs", "/mnt/", "/root/"):
        assert private not in text, private


def test_a_pair_judged_before_the_daily_checks_is_published_without_them_and_still_holds_the_schema(
    daily, tmp_path
):
    """A G3 verdict written before 2026-12-22 has no check 9 to 12 and no eval: each new field is then None."""
    g3 = json.loads(json.dumps(daily.g3))
    for name in ("9_weight_update_equal", "10_r3_route_guard", "11_final_eval", "12_tail_window"):
        del g3["checks"][name]
    del g3["reported_not_gated"]["evals"]
    runs = {
        arm: json.loads(Path(daily.summary["stages"]["e2e"]["run_json"][arm]).read_text())
        for arm in ("off", "on")
    }
    view = report.e2e_view(g3, runs)
    assert view["mechanisms"]["weight_update_equal"] is None and view["mechanisms"]["r3_guard"] is None
    assert view["final_eval"] is None and view["tail_window"] is None and view["evals"] is None
    assert view["mechanisms"]["weight_epochs"]["pass"] is True  # check 3 is as old as the gate
    manifest = json.loads(json.dumps(daily.manifest))
    manifest["track_b"]["runs"][0]["e2e"] = report.sanitize(view)
    for name in ("pair_eval",):
        manifest["track_b"]["runs"][0][name] = None
    for name in ("weight_epochs", "r3_guard"):
        manifest["track_b"]["runs"][0]["served"][name] = None
    assert report.validate(manifest, json.loads(report.SCHEMA_FILE.read_text())) == []


def test_asking_for_the_evidence_stage_still_runs_it_and_publishes_table_b(tmp_path, checkout):
    rc, summary, out = tt.run_track_b(
        tmp_path, checkout, stages="sweep,e2e,evidence", on_log=tt.engine_log(tt.ALL)
    )
    assert (rc, summary["verdict"]) == (0, tb.PASS), summary["reasons"]
    assert (
        set(summary["stages"]) == {"sweep", "e2e", "evidence"}
        and summary["stages"]["evidence"]["state"] == tb.PASS
    )
    env = json.loads((out / "stub_env_track_b_aklr_on_evidence.json").read_text())
    assert (env["AKLR_TRACE"], env["NUM_ROLLOUT"], env["CHECK_WEIGHT_UPDATE_EQUAL"]) == ("all", "5", None)
    assert summary["table_b"]["status"] == "CAPTURED" and summary["table_b"]["sample"] == "steady_state"
    assert (
        summary["table_a"]["from"] == "track_b_aklr_on_evidence"
        and summary["evidence_served"]["state"] == "SERVED"
    )
    # the timed arm is still judged on its own log, its guard with the pair's checks
    assert (
        summary["served"]["operators_judged_on"] == "track_b_aklr_on"
        and summary["served"]["weight_epochs"]["expected"] == 13
    )
    results = tmp_path / "results"
    assert (
        report.main(
            ["track-b", "--run-dir", str(out), "--results", str(results), "--docs", str(tmp_path / "docs")]
        )
        == 0
    )
    (entry,) = json.loads((results / "manifest.json").read_text())["track_b"]["runs"]
    assert (
        entry["table_b"]["status"] == "CAPTURED"
        and "note" not in entry["table_b"]
        and entry["e2e"]["final_eval"]["pass"] is True
    )


# ------------------------------------------------------------------ a recipe that asks for less


def test_a_recipe_that_switches_the_checks_off_asks_neither_miles_nor_g3_for_them(tmp_path, checkout):
    def less(track: dict) -> None:
        track["e2e"].update(
            expect_weight_epochs=False, check_weight_update_equal=False, r3_guard=False, tail_window=None
        )
        track["e2e"]["eval"]["skip_eval_before_train"] = False

    rc, summary, out = tt.run_track_b(
        tmp_path, checkout, stages="e2e", on_log=tt.engine_log(tt.ALL), change=less
    )
    assert (rc, summary["verdict"]) == (0, tb.PASS), summary["reasons"]
    env = {arm: json.loads((out / f"stub_env_track_b_aklr_{arm}.json").read_text()) for arm in ("off", "on")}
    for arm in ("off", "on"):
        assert env[arm]["CHECK_WEIGHT_UPDATE_EQUAL"] is None
        assert (
            "--skip-eval-before-train" not in env[arm]["EXTRA_MILES_ARGS"]
            and "--eval-interval 12" in env[arm]["EXTRA_MILES_ARGS"]
        )
        log = (out / f"track_b_aklr_{arm}.log").read_text()
        assert "--check-weight-update-equal" not in log and "[WeightChecker]" not in log
        assert summary["stages"]["e2e"]["arms"][arm]["fixed_eval"]["before_training"] is True
        assert sorted(summary["stages"]["e2e"]["arms"][arm]["fixed_eval"]["scores"]) == ["0", "11"]
    assert env["off"]["EXTRA_MILES_ARGS"].replace("aklr_off", "aklr_on") == env["on"]["EXTRA_MILES_ARGS"]
    g3 = summary["stages"]["e2e"]["g3"]
    said = g3["thresholds"]
    assert (
        said["expect_weight_epochs"],
        said["expect_weight_update_equal"],
        said["expect_r3_guard"],
        said["tail_window"],
    ) == (None, False, False, 0)
    assert not {"9_weight_update_equal", "10_r3_route_guard", "12_tail_window"} & set(g3["checks"])
    assert g3["checks"]["3_weight_epochs_and_no_traceback"]["expected_epochs"] is None
    # the eval before training is logged under rollout id 0 and holds the engines: step 1 starts late, and is no steady step
    final = g3["checks"]["11_final_eval"]
    assert (
        final["pass"]
        and final["arms"]["on"]["evals_in_file"] == 2
        and final["arms"]["on"]["steps_trained"] == 12
    )
    assert [e["rollout_id"] for e in g3["reported_not_gated"]["evals"]["on"]] == [0, 11]
    assert g3["checks"]["5_steady_state"]["arms"]["on"]["eval_delayed_steps"] == [1]
    assert summary["served"]["weight_epochs"] is None and summary["served"]["r3_guard"] is None

    # and a pair without an eval needs no eval set at all
    def no_eval(track: dict) -> None:
        track["e2e"]["eval"]["enabled"] = False

    rc, summary, out = tt.run_track_b(
        tmp_path, checkout, stages="e2e", on_log=tt.engine_log(tt.ALL), change=no_eval, eval_dir=None
    )
    assert (rc, summary["verdict"]) == (0, tb.PASS), summary["reasons"]
    assert "11_final_eval" not in summary["stages"]["e2e"]["g3"]["checks"]
    assert json.loads((out / "stub_env_track_b_aklr_on.json").read_text())["EXTRA_MILES_ARGS"] is None


# ------------------------------------------------------------------ the weight epochs


def epochs_as(epochs) -> str:
    return ",".join(str(e) for e in epochs)


@pytest.mark.parametrize(("logged", "said", "g3_fails"), [
    (list(range(1, 13)), "expected 1..13", True),                     # one epoch short: the last sync is missing
    ([1, 2, 2, *range(3, 14)], "not strictly increasing", True),      # an epoch logged twice
    ([2, 1, *range(3, 14)], "not strictly increasing", False),        # every epoch once, out of order
], ids=["short_by_one", "logged_twice", "out_of_order"])  # fmt: skip
def test_weight_epochs_that_are_short_logged_twice_or_out_of_order_fail_the_guard_and_the_run(
    tmp_path, checkout, logged, said, g3_fails
):
    rc, summary, _out = tt.run_track_b(tmp_path, checkout, stages="e2e", on_log=tt.engine_log(tt.ALL),
                                       env={"STUB_WEIGHT_EPOCHS": epochs_as(logged)})  # fmt: skip
    assert (rc, summary["verdict"]) == (1, tb.FAIL)
    guard = summary["served"]["startup_guard"]
    assert (
        guard["pass"] is False
        and len(guard["errors"]) == 4
        and all("weight epochs" in e and said in e for e in guard["errors"])
    )
    assert any(
        "engine guard (startup, weight epochs, routing replay)" in reason for reason in summary["reasons"]
    )
    counted = summary["served"]["weight_epochs"]["schedulers"]["scheduler pid=501"]
    assert counted["strictly_increasing"] is ("increasing" not in said) and counted["logged"] == len(logged)
    errors = summary["fingerprint"]["weight_update_errors"]
    assert [e for e in errors if e.startswith("e2e: [scheduler pid=501] weight epochs")] and not summary[
        "fingerprint"
    ]["hook_errors"]
    g3 = summary["stages"]["e2e"]["g3"]
    assert ("3_weight_epochs_and_no_traceback" in g3["failed_checks"]) is g3_fails
    assert ("e2e:3_weight_epochs_and_no_traceback" in errors) is g3_fails
    # the pair's own numbers may hold (G3 counts lines, not their order): the run is red on the guard all the same
    assert summary["stages"]["e2e"]["state"] == (tb.FAIL if g3_fails else tb.PASS)
    assert (
        summary["served"]["state"] == "SERVED"
    )  # the operators were served: it is the updates that are in doubt


def test_an_arm_cut_short_by_a_cancellation_is_incomplete_and_is_not_failed_for_the_epochs_it_never_made(
    tmp_path, checkout
):
    """The AKLR-on arm was killed after its ninth weight sync. The epochs it did not live to make are the cut's
    doing: the guard is not told to count them, and the pair is INCOMPLETE once the scheduler's record says so."""
    recipe = {"steps": 12, "expect_weight_epochs": True, "r3_guard": True}
    assert (
        tb.pair_guard(recipe, None)
        == {"weight_epochs": 13, "r3": True}
        == tb.pair_guard(recipe, {"state": tb.PASS})
    )
    assert tb.pair_guard(recipe, {"cut_short": {"on": 15}}) == {"weight_epochs": None, "r3": True}
    assert tb.pair_guard(recipe, {"killed": {"on": 9}}) == {"weight_epochs": None, "r3": True}
    assert tb.pair_guard({"steps": 12}, None) == {"weight_epochs": None, "r3": False}
    rc, summary, out = tt.run_track_b(tmp_path, checkout, stages="e2e", on_log=tt.engine_log(tt.ALL),
                                      env={"STUB_WEIGHT_EPOCHS": epochs_as(range(1, 10)), "STUB_RC_track_b_aklr_on": "143"})  # fmt: skip
    # as the job itself saw it: an arm a signal ended, and no record of who sent it
    assert (rc, summary["verdict"]) == (1, tb.FAIL) and summary["stages"]["e2e"]["killed"] == {"on": 15}
    assert summary["served"]["startup_guard"]["pass"] is True and summary["served"]["weight_epochs"] is None
    assert tb.main(["reread", "--run-dir", str(out), "--out", "reread.json", "--aklr-root", checkout, "--config", str(tmp_path / "rl_e2e.yaml"),
                    "--scheduler-state", "CANCELLED 00:41:10 by 1001"]) == 0  # fmt: skip
    read = json.loads((out / "reread.json").read_text())
    assert read["verdict"] == tb.INCOMPLETE and read["stages"]["e2e"]["cut_short"] == {"on": 15}
    assert "cut short" in read["reasons"][0] and not any(
        "weight epochs" in reason for reason in read["reasons"]
    )
    assert (
        read["served"]["startup_guard"] == {"pass": True, "errors": []}
        and read["served"]["weight_epochs"] is None
    )
    assert (
        read["served"]["r3_guard"]["pass"] is True
    )  # what the arm did log is still held to the routing replay
    # the same log of an arm that ended by itself is held to all its epochs
    summary["stages"]["e2e"]["arms"]["on"]["rc"] = 0
    (out / "ended.json").write_text(json.dumps(summary))
    assert tb.main(["reread", "--run-dir", str(out), "--summary", "ended.json", "--out", "reread_ended.json", "--aklr-root", checkout,
                    "--config", str(tmp_path / "rl_e2e.yaml")]) == 0  # fmt: skip
    ended = json.loads((out / "reread_ended.json").read_text())
    assert ended["verdict"] == tb.FAIL and all(
        "expected 1..13" in e for e in ended["served"]["startup_guard"]["errors"]
    )
    assert len(ended["fingerprint"]["weight_update_errors"]) == 5  # the four schedulers, and G3's own count


EPOCHS = range(1, 14)  # a 12-step arm: one at the first sync, one a step


def scheduler_lines(epochs=EPOCHS, moe: str | None = "fallback") -> str:
    """What the schedulers tt.engine_log confirms log beside it in a daily arm: their weight epochs, and the
    route decision of the two MoE block routes (as the stand-in runner writes them)."""
    lines = [f"(CommandActor pid=1{pid}) [2026-12-21 12:{position:02d}:24 PID{pid}] aklr weight epoch {epoch} (end_weight_update): "
             "0 callbacks, weight_loader on 784 of 966 parameters" for position, epoch in enumerate(epochs) for pid in tt.PIDS]  # fmt: skip
    if moe:
        lines += [f"[aklr plugin] pid={pid} framework=sglang target={route} route=aklr.plugins.sglang.models.qwen2_moe.api._forward "
                  f"result={moe} reason={'out_of_contract' if moe == 'fallback' else '-'}" for pid in tt.PIDS for route in vts.MOE_BLOCK_ROUTES]  # fmt: skip
    return "\n".join(lines) + "\n"


def guarded(checkout_path: str, log: str, **asked) -> dict:
    context = {"n_engines": 4, "aklr_sha": tt.SHA, "aiter_mode": "stack", "aklr_root": checkout_path}
    return tb.judge_served(log, log, tt.REGISTERED, context, **asked)


def test_the_guard_reports_each_schedulers_epochs_and_asks_for_nothing_it_was_not_told_to(checkout):
    log = tt.engine_log(tt.ALL) + scheduler_lines()
    asked = guarded(checkout, log, weight_epochs=13, r3=True)
    assert asked["startup_guard"] == {"pass": True, "errors": []} and asked["state"] == "SERVED"
    assert asked["weight_epochs"]["schedulers"]["scheduler pid=504"] == {
        "logged": 13,
        "last": 13,
        "strictly_increasing": True,
    }
    assert asked["r3_guard"]["pass"] is True
    plain = guarded(
        checkout, tt.engine_log(tt.ALL)
    )  # the evidence run, a run before the daily checks: not held to them
    assert (
        plain["startup_guard"]["pass"] is True
        and plain["weight_epochs"] is None
        and plain["r3_guard"] is None
    )
    # one scheduler of the four missed its last update: it is named, the others are not
    one_short = log.replace("PID503] aklr weight epoch 13 ", "PID503] aklr weight epoch 12 ")
    errors = guarded(checkout, one_short, weight_epochs=13)["startup_guard"]["errors"]
    assert len(errors) == 2 and all(e.startswith("[scheduler pid=503] weight epochs") for e in errors)
    prints = tb.fingerprint({"e2e": {"state": tb.PASS}}, guarded(checkout, one_short, weight_epochs=13), None)
    assert (
        len(prints["weight_update_errors"]) == 2
        and prints["hook_errors"] == []
        and prints["provider_errors"] == []
    )


# ------------------------------------------------------------------ G3 on a made-up pair


CMD = "CMD: python3 train_async.py --num-rollout 12 --check-weight-update-skip-list visual --check-weight-update-equal"
COMPARED = [f"(CommandActor pid={10 + e}) [2026-01-01 00:02:30 PID{20 + e}] [WeightChecker] handle action=compare allow_quant_error=False"
            for e in range(4)]  # fmt: skip
UNEQUAL = "(CommandActor pid=11) [2026-01-01 00:02:31 PID21] AssertionError: check tensor equality failed: model.layers.3.mlp.experts.0.down_proj.weight"
MOE_FALLBACK = [f"[aklr plugin] pid=20 framework=sglang target={route} route=aklr.plugins.sglang.models.qwen2_moe.api._forward "
                "result=fallback reason=out_of_contract" for route in vts.MOE_BLOCK_ROUTES]  # fmt: skip


def pair(tmp_path: Path, *flags: str, steps: int = 12, off: list[dict] | None = None, on: list[dict] | None = None,
         off_log: tuple | list = (), on_log: tuple | list = (), epochs: int | None = None) -> dict:  # fmt: skip
    """G3 on a made-up pair as a daily one leaves it: run JSONs of `steps` steps an arm, an AKLR-on log with the
    weight epochs 1..steps + 1 of four engines (or 1..`epochs`), and whatever lines a test adds to either log."""
    out = tmp_path / "g3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "off.json").write_text(json.dumps(g3t.run_json(g3t.arm(steps) if off is None else off)))
    (out / "on.json").write_text(json.dumps(g3t.run_json(g3t.arm(steps) if on is None else on)))
    (tmp_path / "g3_aklr_off.log").write_text("\n".join([*g3t.engine_lines(), *off_log]) + "\n")
    (tmp_path / "g3_aklr_on.log").write_text("\n".join([*g3t.engine_lines(), *g3t.aklr_on_lines(steps + 1 if epochs is None else epochs),
                                                        *on_log]) + "\n")  # fmt: skip
    args = g3_verdict.build_parser().parse_args(["--logs", str(tmp_path), "--out", str(out), "--off-id", "off", "--on-id", "on",
                                                 "--steps", str(steps), *flags])  # fmt: skip
    return g3_verdict.verdict(args)


DAILY = ("--fixed-length", "--max-steps", "25", "--skip-first", "4", "--min-steady-steps", "15")


def test_a_pair_of_a_fixed_length_may_run_25_steps_an_arm_and_a_pair_with_a_top_up_still_stops_at_18(
    tmp_path,
):
    result = pair(tmp_path, *DAILY, "--expect-weight-epochs", "26", steps=25)
    assert result["state"] == "PASS" and result["exit_code"] == 0
    assert result["checks"]["1_both_runs_finished"]["max_steps_an_arm"] == 25
    assert result["checks"]["5_steady_state"]["common_legal_steady_steps"] == list(
        range(4, 25)
    )  # 21 steady steps in a row
    assert (
        result["thresholds"]["fixed_length"],
        result["thresholds"]["max_steps"],
        result["thresholds"]["topup_done"],
    ) == (True, 25, True)
    for flags in (
        (),
        ("--max-steps", "25"),
        ("--topup-done",),
    ):  # without --fixed-length the cap of a topped-up pair holds
        with pytest.raises(SystemExit, match="at most 18 in all"):
            pair(tmp_path, *flags, steps=25)
    # the length is what the pair is told, not a new cap for everyone: 25 asked for, 26 run
    over = pair(tmp_path, *DAILY, steps=25, off=g3t.arm(26), on=g3t.arm(26), epochs=27)
    assert over["state"] == "FAIL" and over["failed_checks"] == ["1_both_runs_finished"]
    # --max-steps left out, the pair's own length is its cap
    assert (
        pair(tmp_path, "--fixed-length", steps=25)["checks"]["1_both_runs_finished"]["max_steps_an_arm"] == 25
    )


def test_a_fixed_length_pair_short_of_steady_steps_is_insufficient_and_is_never_asked_to_top_up(tmp_path):
    result = pair(tmp_path, *DAILY, steps=25, off=g3t.backlog_until(12, 25))
    steady = result["checks"]["5_steady_state"]
    assert steady["common_legal_steady_steps"] == list(range(13, 25)) and "topup" not in steady
    assert (
        result["state"] == "INSUFFICIENT_STEADY_STEPS"
        and result["exit_code"] == 4
        and result["failed_checks"] == []
    )
    assert tb.e2e_stage({"g3": result})["state"] == tb.INCOMPLETE


def test_g3_counts_the_weight_epochs_of_a_25_step_pair_from_the_first_sync_to_the_last_step(tmp_path):
    whole = pair(tmp_path, *DAILY, "--expect-weight-epochs", "26", steps=25)["checks"][
        "3_weight_epochs_and_no_traceback"
    ]
    assert (whole["pass"], whole["expected_epochs"], whole["last_epoch"], whole["engines_per_epoch"]) == (
        True,
        26,
        26,
        [4],
    )
    short = pair(tmp_path, *DAILY, "--expect-weight-epochs", "26", steps=25, epochs=25)
    assert short["failed_checks"] == ["3_weight_epochs_and_no_traceback"] and short["state"] == "FAIL"
    assert (
        pair(tmp_path, *DAILY, steps=25, epochs=25)["state"] == "PASS"
    )  # not asked for: the gate's own, looser count
    # an engine that logged one epoch twice: five lines of it, not four
    twice = pair(tmp_path, *DAILY, "--expect-weight-epochs", "26", steps=25,
                 on_log=["(CommandActor pid=10) aklr weight epoch 7 (end_weight_update): 0 callbacks, weight_loader on 784 of 966 parameters"])  # fmt: skip
    assert twice["failed_checks"] == ["3_weight_epochs_and_no_traceback"]
    assert twice["checks"]["3_weight_epochs_and_no_traceback"]["engines_per_epoch"] == [4, 5]
    assert tb.fingerprint({"e2e": {"state": tb.FAIL, "g3": twice}}, None, None)["weight_update_errors"] == [
        "e2e:3_weight_epochs_and_no_traceback"
    ]


@pytest.mark.parametrize(("off_log", "on_log", "arm", "found"), [
    ([*COMPARED], [CMD, *COMPARED], "off", {"requested": False, "compares": 4, "unequal_tensors": 0}),            # the flag never reached Miles
    ([CMD, *COMPARED], [CMD], "on", {"requested": True, "compares": 0, "unequal_tensors": 0}),                    # no engine compared
    ([CMD, *COMPARED], [CMD, *COMPARED, UNEQUAL], "on", {"requested": True, "compares": 4, "unequal_tensors": 1}),  # a tensor differs
    ([CMD, *COMPARED, UNEQUAL], [CMD, *COMPARED], "off", {"requested": True, "compares": 4, "unequal_tensors": 1}),
])  # fmt: skip
def test_a_weight_update_check_that_was_not_requested_never_compared_or_found_a_tensor_unequal_fails_check_9(
    tmp_path, off_log, on_log, arm, found
):
    result = pair(tmp_path, "--expect-weight-update-equal", off_log=off_log, on_log=on_log)
    assert result["state"] == "FAIL" and result["failed_checks"] == ["9_weight_update_equal"]
    check = result["checks"]["9_weight_update_equal"]
    assert {k: check[arm][k] for k in found} == found and check[arm]["pass"] is False
    assert check["on" if arm == "off" else "off"]["pass"] is True
    prints = tb.fingerprint({"e2e": {"state": tb.FAIL, "g3": result}}, None, None)
    assert prints["weight_update_errors"] == ["e2e:9_weight_update_equal"] and prints["failed_checks"] == [
        "e2e:9_weight_update_equal"
    ]


def test_a_weight_update_check_that_compared_and_found_nothing_passes_and_is_not_looked_for_unless_asked(
    tmp_path,
):
    result = pair(tmp_path, "--expect-weight-update-equal", off_log=[CMD, *COMPARED], on_log=[CMD, *COMPARED])
    assert result["state"] == "PASS" and result["checks"]["9_weight_update_equal"]["pass"] is True
    silent = pair(tmp_path)  # neither arm was asked to check: the gate does not look
    assert silent["state"] == "PASS" and "9_weight_update_equal" not in silent["checks"]
    assert silent["thresholds"]["expect_weight_update_equal"] is False


# ------------------------------------------------------------------ the routing-replay guard


SELECT_EXPERTS_ROUTED = (f"[aklr plugin] pid=501 framework=sglang target={vts.SELECT_EXPERTS} "
                         "route=aklr.plugins.sglang.layers.moe.api._select_experts result=fallback reason=out_of_contract")  # fmt: skip
R3_CASES = [
    # select_experts among the hooks a scheduler confirmed
    (lambda log: log.replace(f"pid=502 targets=sglang.x.init,{tt.ROUTES}", f"pid=502 targets=sglang.x.init,{tt.ROUTES},{vts.SELECT_EXPERTS}")
     .replace("aklr applied 9/9 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid=502", "aklr applied 10/10 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid=502"),
     "select_experts is hooked in pid 502 (scheduler)"),
    # a route decision of select_experts, whatever it decided
    (lambda log: log + SELECT_EXPERTS_ROUTED + "\n", "an [aklr plugin] line routes select_experts"),
    # a whole MoE block served as one op: its router never ran, and the routed experts were not recorded
    (lambda log: log.replace(f"pid=503 framework=sglang target={vts.MOE_BLOCK_ROUTES[0]} route=aklr.plugins.sglang.models.qwen2_moe.api._forward "
                             "result=fallback reason=out_of_contract",
                             f"pid=503 framework=sglang target={vts.MOE_BLOCK_ROUTES[0]} route=aklr.plugins.sglang.models.qwen2_moe.api._forward "
                             "result=served reason=-"),
     f"{vts.MOE_BLOCK_ROUTES[0]} was served by AKLR with the routing replay on"),
    # the same at op level (AKLR_TRACE=op prints no route line): a served op of a block contract
    (lambda log: no_block_route_lines(log) + "[aklr op] pid=504 contract=qwen2_moe_mxfp4_router_experts@1.0 scenario=qwen2_moe_block "
                                             "point=tokens=1 result=served kernel=triton:qwen2_moe_block:0123456789ab reason=-\n",
     "a whole MoE block was served with the routing replay on: qwen2_moe_mxfp4_router_experts@1.0 by triton:qwen2_moe_block:0123456789ab"),
    # no route line of the block and no op line of a scheduler: the log shows nothing either way, and that is not a pass
    (lambda log: "".join(line for line in no_block_route_lines(log).splitlines(keepends=True) if "[aklr op]" not in line),
     "the log cannot show whether a MoE block was served"),
    # the schedulers did not hook the block routes at all: their op lines say nothing of the block
    (lambda log: no_block_route_lines(log).replace(vts.MOE_BLOCK_ROUTES[0], "sglang.x.a").replace(vts.MOE_BLOCK_ROUTES[1], "sglang.x.b"),
     "the schedulers' `aklr applied` lines name no block route"),
]  # fmt: skip


def no_block_route_lines(log: str) -> str:
    return "".join(
        line
        for line in log.splitlines(keepends=True)
        if "Qwen2MoeSparseMoeBlock" not in line or "[aklr plugin]" not in line
    )


def test_the_guard_is_judged_on_the_op_level_trace_where_the_arm_prints_no_route_line(checkout):
    """The daily timed arm runs with AKLR_TRACE=op, and AKLR then prints no `[aklr plugin]` line (the first real
    25-step pair, 2026-12-22: 4171 op lines, no route line). The schedulers hooked the block routes and every
    distinct dispatch is in the op trace: no served op of a block contract there is the evidence."""
    healthy = tt.engine_log(tt.ALL) + scheduler_lines()
    assert vts.r3_guard(healthy)["judged_on"] == "route"
    op_only = no_block_route_lines(healthy)
    found = vts.r3_guard(op_only)
    assert found["pass"] is True and found["judged_on"] == "op" and found["problems"] == []
    assert (
        found["moe_block_routes_hooked"] is True
        and found["scheduler_op_lines"] > 0
        and found["moe_block_ops_served"] == []
    )
    # the experts alone served on what sglang routed is no whole block: the provider's BF16 experts, the fp8 experts
    for contract in ("fused_moe_bf16@1.0", "qwen2_moe_fp8_experts@1.0", "gemm@1.0"):
        line = f"[aklr op] pid=501 contract={contract} scenario=s point=tokens=1 result=served kernel=flydsl:s:0123456789ab reason=-\n"
        assert vts.r3_guard(op_only + line)["pass"] is True
    for contract in (
        "qwen2_moe_router@1.0",
        "qwen2_moe_fp8_router_experts@1.0",
        "qwen2_moe_mxfp4_router_experts@1.0",
        "qwen2_moe_mxfp4_moe@1.0",
    ):
        line = f"[aklr op] pid=501 contract={contract} scenario=s point=tokens=1 result=served kernel=triton:s:0123456789ab reason=-\n"
        assert vts.r3_guard(op_only + line)["pass"] is False
    assert guarded(checkout, op_only, weight_epochs=13, r3=True)["startup_guard"]["pass"] is True


@pytest.mark.parametrize(
    ("spoil", "said"),
    R3_CASES,
    ids=["hooked", "routed", "block_served", "block_op_served", "no_trace", "block_not_hooked"],
)
def test_the_routing_replay_guard_fails_on_a_hooked_or_routed_select_experts_a_served_moe_block_or_no_block_route(
    checkout, spoil, said
):
    healthy = tt.engine_log(tt.ALL) + scheduler_lines()
    assert vts.r3_guard(healthy)["pass"] is True
    log = spoil(healthy)
    assert log != healthy
    found = vts.r3_guard(log)
    assert found["pass"] is False and len(found["problems"]) == 1 and said in found["problems"][0]
    # as part of the timed arm's guard: an error of the run, FAIL whatever the pair measured
    served = guarded(checkout, log, weight_epochs=13, r3=True)
    assert served["startup_guard"]["pass"] is False and served["r3_guard"]["pass"] is False
    assert [e for e in served["startup_guard"]["errors"] if e.startswith("[run] [R3 GUARD] ") and said in e]
    verdict, reasons = tb.decide(
        {"sweep": {"state": tb.PASS}, "e2e": {"state": tb.PASS}}, served, ["sweep", "e2e"]
    )
    # (a log with no op line at all served nothing registered: that run is invalid before it is anything else)
    assert verdict in (tb.FAIL, tb.INVALID_NO_TARGET)
    assert verdict == tb.INVALID_NO_TARGET or any("engine guard" in reason for reason in reasons)
    prints = tb.fingerprint({"e2e": {"state": tb.PASS}}, served, None)
    assert any("[R3 GUARD]" in e for e in prints["hook_errors"]) and prints["weight_update_errors"] == []
    if (
        "name no block route" not in said
    ):  # (schedulers without the audited routes fail their startup guard anyway)
        assert (
            guarded(checkout, log, weight_epochs=13)["startup_guard"]["pass"] is True
        )  # not asked to hold it: not held


@pytest.mark.parametrize(("on_log", "passes", "said"), [
    (MOE_FALLBACK, True, None),
    ([], False, "the log cannot show whether a MoE block was served"),
    ([MOE_FALLBACK[0], MOE_FALLBACK[1].replace("result=fallback reason=out_of_contract", "result=served reason=-")], False, "was served by AKLR"),
    ([*MOE_FALLBACK, SELECT_EXPERTS_ROUTED], False, "routes select_experts"),
    ([*MOE_FALLBACK, f"aklr applied 2/2 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid=20 targets=sglang.x.init,{vts.SELECT_EXPERTS}"],
     False, "select_experts is hooked in pid 20 (scheduler)"),
])  # fmt: skip
def test_g3_check_10_is_the_same_guard_on_the_aklr_on_arms_log(tmp_path, on_log, passes, said):
    result = pair(tmp_path, "--expect-r3-guard", on_log=on_log)
    check = result["checks"]["10_r3_route_guard"]
    assert check["pass"] is passes and result["state"] == ("PASS" if passes else "FAIL")
    assert result["failed_checks"] == ([] if passes else ["10_r3_route_guard"])
    assert (check["problems"] == []) if passes else (said in check["problems"][0])
    assert "10_r3_route_guard" not in pair(tmp_path, on_log=on_log)["checks"]  # not asked for: not looked at


def test_a_moe_block_served_in_the_timed_arm_fails_the_run_on_the_guard_and_on_check_10(tmp_path, checkout):
    rc, summary, _out = tt.run_track_b(
        tmp_path, checkout, stages="e2e", on_log=tt.engine_log(tt.ALL), env={"STUB_MOE_BLOCK": "served"}
    )
    assert (rc, summary["verdict"]) == (1, tb.FAIL)
    assert summary["stages"]["e2e"]["g3"]["failed_checks"] == ["10_r3_route_guard"]
    guard = summary["served"]["startup_guard"]
    # the timed arm is traced at op level: the served block is an op line of a block contract
    assert (
        guard["pass"] is False
        and len(guard["errors"]) == 1
        and "[R3 GUARD] a whole MoE block was served" in guard["errors"][0]
    )
    assert summary["served"]["r3_guard"]["moe_block_ops_served"] == [
        "qwen2_moe_mxfp4_router_experts@1.0 by triton:qwen2_moe_block:0123456789ab"
    ]
    assert len(summary["fingerprint"]["hook_errors"]) == 1 and summary["fingerprint"]["failed_checks"] == [
        "e2e:10_r3_route_guard"
    ]


# ------------------------------------------------------------------ the eval after the last step


def scores_file(path: Path, rewards: list[int], rollout: int = 11) -> str:
    """An arm's score file as runners/eval_scores_hook.py writes it: one eval, under the rollout id given."""
    path.write_text("".join(json.dumps({"rollout_id": rollout, "dataset": "math500_100", "index": i, "problem": i, "reward": r,
                                        "truncated": False}) + "\n" for i, r in enumerate(rewards)))  # fmt: skip
    return str(path)


def scored(
    tmp_path: Path, off: list[int] | None, on: list[int] | None, *flags: str, rollout: int = 11
) -> dict:
    files = [flag for arm, rewards in (("off", off), ("on", on))
             for flag in (f"--eval-scores-{arm}", scores_file(tmp_path / f"{arm}.jsonl", rewards, rollout) if rewards is not None
                          else str(tmp_path / f"no_{arm}.jsonl"))]  # fmt: skip
    return pair(tmp_path, *files, *flags)


def test_an_eval_within_the_tolerance_or_better_holds_the_pair(tmp_path):
    same = scored(tmp_path, [1] * 90 + [0] * 10, [1] * 88 + [0] * 12)  # two problems lost of 100: inside 0.05
    final = same["checks"]["11_final_eval"]
    assert same["state"] == "PASS" and (final["pass"], final["state"]) == (True, "WITHIN_TOLERANCE")
    assert (final["paired"]["diff"], final["paired"]["off_only"], final["paired"]["on_only"]) == (-0.02, 2, 0)
    assert (final["arms"]["off"]["correct"], final["arms"]["on"]["correct"]) == (90, 88) and final[
        "delta"
    ] == 0.05
    # worse by more than the tolerance on a small set whose interval still reaches zero: not shown, not failed
    small = scored(tmp_path, [1, 1, 1, 1, 0, 0, 1, 0, 1, 0], [1, 1, 1, 0, 0, 1, 0, 0, 1, 0])["checks"][
        "11_final_eval"
    ]
    assert (
        small["paired"]["diff"] == -0.1
        and small["paired"]["ci95"][1] >= 0
        and (small["pass"], small["state"]) == (True, "WITHIN_TOLERANCE")
    )
    better = scored(tmp_path, [1] * 70 + [0] * 30, [1] * 90 + [0] * 10)
    assert better["state"] == "PASS" and better["checks"]["11_final_eval"]["state"] == "BETTER"
    assert "11_final_eval" not in pair(tmp_path)["checks"]  # no score file named: the pair has no eval


def test_an_aklr_on_arm_that_evaluates_worse_than_the_tolerance_fails_check_11(tmp_path):
    result = scored(tmp_path, [1] * 90 + [0] * 10, [1] * 70 + [0] * 30)
    final = result["checks"]["11_final_eval"]
    assert result["state"] == "FAIL" and result["failed_checks"] == ["11_final_eval"]
    assert (final["pass"], final["state"], final["paired"]["diff"]) == (False, "WORSE", -0.2) and final[
        "paired"
    ]["ci95"][1] < 0
    assert final["paired"]["mcnemar_p"] < 0.001
    # a wider tolerance is the recipe's to set, and G3 is told it
    assert (
        scored(tmp_path, [1] * 90 + [0] * 10, [1] * 70 + [0] * 30, "--eval-delta", "0.25")["state"] == "PASS"
    )
    (metric,) = tb.fingerprint({"e2e": {"state": tb.FAIL, "g3": result}}, None, None)["metrics_out_of_line"]
    assert (
        metric["leg"] == "e2e"
        and metric["metric"] == "eval after the last step"
        and metric["limit"] == "on - off >= -0.05"
    )
    assert (metric["by_step"]["off"], metric["by_step"]["on"]) == (
        0.9,
        0.7,
    ) and "70/100 against off 90/100" in metric["by_step"]["why"]


@pytest.mark.parametrize(("off", "on", "rollout", "why"), [
    ([1] * 20, None, 11, "no eval scores of the AKLR-on arm"),
    (None, None, 11, "no eval scores of the AKLR-off / AKLR-on arm"),
    ([1] * 20, [1] * 20, 5, "not after the run's last (12)"),          # an eval in mid-run is not the pair's eval
    ([1] * 20, [1] * 19, 11, "not evaluated on the same problems"),
])  # fmt: skip
def test_a_pair_without_both_arms_eval_after_the_last_step_fails_as_not_run(tmp_path, off, on, rollout, why):
    result = scored(tmp_path, off, on, rollout=rollout)
    final = result["checks"]["11_final_eval"]
    assert result["state"] == "FAIL" and result["failed_checks"] == ["11_final_eval"]
    assert (
        (final["pass"], final["state"]) == (False, "NOT_RUN")
        and why in final["why"]
        and "paired" not in final
    )
    (metric,) = tb.fingerprint({"e2e": {"state": tb.FAIL, "g3": result}}, None, None)["metrics_out_of_line"]
    assert why in metric["by_step"]["why"]


def test_a_worse_eval_or_an_arm_that_made_none_fails_the_daily_run_with_the_eval_in_its_fingerprint(
    tmp_path, checkout
):
    worse = {"off": [1] * 18 + [0] * 2, "on": [1] * 6 + [0] * 14}
    rc, summary, _out = tt.run_track_b(
        tmp_path, checkout, stages="e2e", on_log=tt.engine_log(tt.ALL), scores=worse
    )
    assert (rc, summary["verdict"]) == (1, tb.FAIL) and summary["reasons"] == [
        "e2e: G3 FAIL: ['11_final_eval']"
    ]
    final = summary["stages"]["e2e"]["g3"]["checks"]["11_final_eval"]
    assert (final["state"], final["paired"]["diff"], final["paired"]["off_only"]) == ("WORSE", -0.6, 12)
    (metric,) = summary["fingerprint"]["metrics_out_of_line"]
    assert metric["metric"] == "eval after the last step" and (
        metric["by_step"]["off"],
        metric["by_step"]["on"],
    ) == (0.9, 0.3)
    assert (
        summary["served"]["startup_guard"]["pass"] is True
        and summary["fingerprint"]["weight_update_errors"] == []
    )
    # the AKLR-on arm ended 0 and left no score: the eval is part of the pair, and its absence is not a pass
    rc, summary, out = tt.run_track_b(
        tmp_path, checkout, stages="e2e", on_log=tt.engine_log(tt.ALL), scores={"off": tt.SCORES["off"]}
    )
    assert (rc, summary["verdict"]) == (1, tb.FAIL)
    final = summary["stages"]["e2e"]["g3"]["checks"]["11_final_eval"]
    assert (final["state"], final["arms"]["on"]) == ("NOT_RUN", None) and final["arms"]["off"][
        "correct"
    ] == 15
    assert (
        summary["stages"]["e2e"]["arms"]["on"]["fixed_eval"]["scores"] == {}
        and not (out / "e2e" / "eval_scores_track_b_aklr_on.jsonl").exists()
    )


# ------------------------------------------------------------------ the last steps' window


def test_a_reward_or_a_kl_loss_that_parts_from_the_off_arm_over_the_last_steps_fails_check_12(tmp_path):
    flags = ("--tail-window", "10", "--tail-reward-delta", "0.05", "--tail-kl-loss-ratio", "1.5")
    level = lambda reward, kl: g3t.arm(
        each=lambda n: {"raw_reward": reward + 0.002 * (n % 3), "kl_loss": kl + 1e-5 * (n % 2), "loss": 7e-7}
    )  # noqa: E731
    held = pair(tmp_path, *flags, off=level(0.30, 0.0008), on=level(0.27, 0.0009))
    tail = held["checks"]["12_tail_window"]
    assert held["state"] == "PASS" and tail["pass"] and (tail["steps"], tail["window"]) == ([2, 11], 10)
    assert (
        tail["metrics"]["reward"]["diff"] == pytest.approx(-0.03)
        and tail["metrics"]["reward"]["tolerance"] == 0.05
    )
    assert [row["steps"] for row in tail["curve"]] == [[0, 4], [5, 9], [10, 11]]
    lower = pair(tmp_path, *flags, off=level(0.30, 0.0008), on=level(0.20, 0.0008))
    assert lower["state"] == "FAIL" and lower["failed_checks"] == ["12_tail_window"]
    assert (
        lower["checks"]["12_tail_window"]["failed"] == ["reward"]
        and lower["checks"]["12_tail_window"]["metrics"]["reward"]["status"] == "FAIL"
    )
    (metric,) = tb.fingerprint({"e2e": {"state": tb.FAIL, "g3": lower}}, None, None)["metrics_out_of_line"]
    assert metric["metric"] == "reward of the last steps" and metric["by_step"]["on"] == pytest.approx(0.2022)
    assert metric["by_step"]["off"] == pytest.approx(0.3022) and metric["limit"].startswith(
        "on - off >= -max(0.05"
    )
    drifting = pair(tmp_path, *flags, off=level(0.30, 0.0008), on=level(0.30, 0.0016))
    assert drifting["checks"]["12_tail_window"]["failed"] == ["kl_loss"] and drifting["state"] == "FAIL"
    assert drifting["checks"]["12_tail_window"]["metrics"]["kl_loss"]["ratio"] == pytest.approx(
        1.99, abs=0.01
    )
    # a wider tolerance, and a window that is not asked for
    assert (
        pair(
            tmp_path,
            "--tail-window",
            "10",
            "--tail-reward-delta",
            "0.15",
            off=level(0.30, 0.0008),
            on=level(0.20, 0.0008),
        )["state"]
        == "PASS"
    )
    assert "12_tail_window" not in pair(tmp_path, off=level(0.30, 0.0008), on=level(0.20, 0.0008))["checks"]
    # the reward only: a KL loss the run JSON does not carry is named, and fails nothing
    bare = pair(tmp_path, *flags)["checks"]["12_tail_window"]
    assert bare["pass"] and bare["metrics"]["kl_loss"]["status"] == "NOT_LOGGED"


# ------------------------------------------------------------------ an eval holds the engines


def eval_lines(rollout: int, minute: int) -> list[str]:
    """One eval as Miles logs it: the producers paused, and 89 s later its metrics under the rollout id."""
    return [f"(RolloutExecutor pid=1) [2026-01-01 01:{minute:02d}:00.817 rollout_executor] fully_async_rollout.py:136 - Pausing "
            "fully-async producer submissions for shared-engine eval",
            f"(RolloutExecutor pid=1) [2026-01-01 01:{minute + 1:02d}:29.249 rollout_executor] metrics.py:58 - eval {rollout}: "
            "{'eval/math500_100': 0.9}"]  # fmt: skip


def test_a_step_that_started_late_behind_an_eval_is_not_a_steady_step_and_the_daily_eval_delays_none(
    tmp_path,
):
    """An eval after step 6 (logged under rollout id 5) holds the engines while step 7 (id 6) waits for its batch."""
    mid = [*eval_lines(0, 2), *eval_lines(5, 20)]
    result = pair(tmp_path, off_log=mid, on_log=mid)
    steady = result["checks"]["5_steady_state"]
    assert {arm: steady["arms"][arm]["eval_delayed_steps"] for arm in ("off", "on")} == {
        "off": [1, 6],
        "on": [1, 6],
    }
    assert steady["common_legal_steady_steps"] == [3, 4, 5, 7, 8, 9, 10, 11] and result["state"] == "PASS"
    assert result["reported_not_gated"]["common_legal_steady_steps"]["steps"] == [3, 4, 5, 7, 8, 9, 10, 11]
    assert [(e["rollout_id"], e["wall_s"]) for e in result["reported_not_gated"]["evals"]["on"]] == [
        (0, 89.0),
        (5, 89.0),
    ]
    assert "eval_delayed" not in result["thresholds"]
    # one arm's eval is enough: the step is compared in neither
    one = pair(tmp_path, on_log=eval_lines(5, 20))["checks"]["5_steady_state"]
    assert (one["arms"]["off"]["eval_delayed_steps"], one["arms"]["on"]["eval_delayed_steps"]) == ([], [6])
    assert 6 not in one["common_legal_steady_steps"]
    # the daily form: one eval, under the last step's id; there is no step after it to delay
    last = eval_lines(11, 40)
    daily_form = pair(tmp_path, off_log=last, on_log=last)["checks"]["5_steady_state"]
    assert daily_form["arms"]["on"]["eval_delayed_steps"] == [] and daily_form[
        "common_legal_steady_steps"
    ] == list(range(3, 12))
    # evals that leave too few steady steps make a fixed-length pair INSUFFICIENT, not a pass on what is left
    often = [line for rollout in range(3, 11) for line in eval_lines(rollout, 2 * rollout)]
    assert (
        pair(tmp_path, "--fixed-length", off_log=often, on_log=often)["state"] == "INSUFFICIENT_STEADY_STEPS"
    )


# ------------------------------------------------------------------ the gates' command lines


def test_the_served_gates_command_line_takes_the_weight_epochs_and_the_routing_replay_guard(tmp_path):
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(smoke_verdict.daily_targets(tt.SHA)))

    def gate(text: str, *flags: str) -> tuple[int, dict, str]:
        (tmp_path / "run.log").write_text(text)
        done = subprocess.run([sys.executable, str(ROOT / "gates" / "verify_target_served.py"), "--run-log", str(tmp_path / "run.log"),
                               "--expected-engines", "4", "--aiter-mode", "stack", "--targets", str(targets), "--expect-tested", tt.SHA,
                               "--out-json", str(tmp_path / "served.json"), *flags], capture_output=True, text=True, timeout=60)  # fmt: skip
        return done.returncode, json.loads((tmp_path / "served.json").read_text()), done.stdout

    log = tt.engine_log(tt.ALL) + scheduler_lines()
    rc, result, _said = gate(log, "--expect-weight-epochs", "13", "--expect-r3-guard")
    assert rc == 0 and result["verdict"] == "PASS" and result["r3_guard"]["run"]["pass"] is True
    assert result["weight_epochs"] == {"expected": 13, "schedulers": {
        f"scheduler pid={pid}": {"logged": 13, "last": 13, "strictly_increasing": True} for pid in tt.PIDS}}  # fmt: skip
    rc, result, said = gate(log, "--expect-weight-epochs", "14")
    assert (
        rc == 1
        and said.count("weight epochs [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], expected 1..14") == 4
    )
    rc, result, said = gate(tt.engine_log(tt.ALL) + scheduler_lines(moe="served"), "--expect-r3-guard")
    assert (
        rc == 1 and said.count("FAIL [run] [R3 GUARD]") == 2 and "weight_epochs" not in result
    )  # the two block routes
    # no route line (AKLR_TRACE=op prints none): the schedulers' op lines are what the guard is judged on
    rc, result, said = gate(tt.engine_log(tt.ALL), "--expect-r3-guard")
    assert rc == 0 and result["r3_guard"]["run"]["judged_on"] == "op"
    rc, result, _said = gate(
        tt.engine_log(tt.ALL) + scheduler_lines(moe="served")
    )  # neither asked for: as before
    assert rc == 0 and "weight_epochs" not in result and "r3_guard" not in result


def test_the_runner_adds_the_weight_update_check_to_miles_arguments_only_when_it_is_asked_for():
    """runners/run_miles_grpo.sh cannot run here (Ray, Miles, a GPU): the lines that add the flag are cut from it
    and run by bash as they stand."""
    text = (ROOT / "runners" / "run_miles_grpo.sh").read_text()
    start = text.index('  if [[ "${CHECK_WEIGHT_UPDATE_EQUAL:-0}" == "1" ]]; then\n')
    block = text[start : text.index("  fi\n", start) + len("  fi\n")]
    assert (
        block.splitlines()[1].strip() == "cmd+=(--check-weight-update-equal)" and len(block.splitlines()) == 3
    )
    assert text.count("cmd+=(--check-weight-update-equal)") == 1
    # among Miles's own arguments: before whatever EXTRA_MILES_ARGS adds, after the command is begun, before it is logged
    assert (
        text.index("local cmd=(")
        < start
        < text.index('if [[ -n "${EXTRA_MILES_ARGS}" ]]')
        < text.index("printf 'CMD: %q '")
    )
    for value, added in (("1", "--check-weight-update-equal"), ("0", ""), (None, ""), ("true", ""), ("", "")):
        env = {k: v for k, v in os.environ.items() if k != "CHECK_WEIGHT_UPDATE_EQUAL"} | (
            {} if value is None else {"CHECK_WEIGHT_UPDATE_EQUAL": value}
        )
        done = subprocess.run(["bash", "-c", "set -euo pipefail\ncmd=(python3 train_async.py)\n" + block + 'echo "${cmd[*]:2}"\n'],
                              env=env, capture_output=True, text=True)  # fmt: skip
        assert (done.returncode, done.stdout.strip()) == (0, added), (value, done.stderr)
    assert (
        "CHECK_WEIGHT_UPDATE_EQUAL=0|1" in text.split("set -euo pipefail", 1)[0]
    )  # said among the runner's variables
    assert subprocess.run(["bash", "-n", str(ROOT / "runners" / "run_miles_grpo.sh")]).returncode == 0


def test_the_stand_in_runner_evaluates_when_miles_would(tmp_path):
    """tests/benchmarks/rl_e2e/fakes/miles_runner_stub.py is what the runs above stand on: with scores by dataset it calls the eval
    hook under the rollout ids of Miles's cadence, and `no eval before training` follows the flag."""
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"math500_100": [1, 0, 1]}))

    def evals(name: str, steps: int, miles_args: str, **env) -> tuple[list[int], str]:
        out = tmp_path / name
        done = subprocess.run(["bash", str(Path(__file__).resolve().parent / "fakes" / "miles_runner_stub.sh")], capture_output=True, text=True, env={
            **os.environ, "RUN_NAME": name, "RUN_LOG_DIR": str(out), "NUM_ROLLOUT": str(steps), "EXTRA_MILES_ARGS": miles_args,
            "EXTRA_PYTHONPATH": str(ROOT / "runners"), "RL_EVAL_SCORES_FILE": str(out / "scores.jsonl"), "STUB_EVAL_SCORES": str(scores), **env})  # fmt: skip
        assert done.returncode == 0, done.stderr
        rows = (
            [json.loads(line) for line in (out / "scores.jsonl").read_text().splitlines()]
            if (out / "scores.jsonl").exists()
            else []
        )
        return [row["rollout_id"] for row in rows if row["index"] == 0], (out / f"{name}.log").read_text()

    assert evals("last_only", 25, "--eval-interval 25 --skip-eval-before-train")[0] == [24]
    ids, log = evals("with_before", 25, "--eval-interval 25")
    assert (
        ids == [0, 24]
        and log.count("for shared-engine eval") == 2
        and "metrics.py:58 - eval 24: {'eval/math500_100': 0.6667}" in log
    )
    assert evals("long_run", 50, "--eval-interval 25")[0] == [0, 24, 49]
    assert (
        evals("short_run", 12, "--eval-interval 25 --skip-eval-before-train")[0] == []
    )  # the run ends before its first eval
    ids, log = evals("none_asked", 25, "")
    assert ids == [] and "eval" not in log.replace("eval_scores_hook", "")
    # the weight-update check is logged as the runner logs it: in the command line, and by every engine once
    _ids, log = evals("checked", 2, "", CHECK_WEIGHT_UPDATE_EQUAL="1")
    assert (
        "--check-weight-update-equal" in log.splitlines()[1]
        and log.count("[WeightChecker] handle action=compare") == 4
    )
    _ids, log = evals(
        "not_passed_on", 2, "", CHECK_WEIGHT_UPDATE_EQUAL="1", STUB_WEIGHT_CHECK="not_requested"
    )
    assert "--check-weight-update-equal" not in log and "[WeightChecker]" not in log
    env = json.loads((tmp_path / "checked" / "stub_env_checked.json").read_text())
    assert env["CHECK_WEIGHT_UPDATE_EQUAL"] == "1" and env["NUM_ROLLOUT"] == "2"


# ------------------------------------------------------------------ the page, on a daily run


def rendered(tmp_path: Path, data_js: str, tab: str) -> str:
    """The page with this data, one tab of it, as headless Chromium draws it: the text shown, without the page's own
    code, checked for a value drawn as an object, as undefined or as NaN."""
    page = tmp_path / f"page_{len(list(tmp_path.iterdir()))}"
    page.mkdir()
    shutil.copyfile(ROOT / "site" / "index.html", page / "index.html")
    (page / "data.js").write_text(data_js)
    done = subprocess.run([str(tt.HEADLESS), "--no-sandbox", "--disable-gpu", "--virtual-time-budget=3000", "--dump-dom",
                           f"file://{page}/index.html#{tab}"], capture_output=True, text=True, timeout=120)  # fmt: skip
    dom = (
        done.stdout.split("<script", 1)[0] + done.stdout.rsplit("</script>", 1)[-1]
    )  # what is shown, not the page's own code
    assert "AKLR-RL" in dom and len(dom) > 2000
    for bad in ("[object Object]", "undefined", "NaN", 'class="err"'):
        assert bad not in dom, (tab, bad)
    return " ".join(re.sub(r"<[^>]+>", " ", dom).split())  # as it reads, whatever element each word is in


@pytest.mark.skipif(not tt.HEADLESS.is_file(), reason="no headless Chromium on this machine")
@pytest.mark.parametrize(("tab", "shown"), [
    ("health", ["Mechanisms of the pair", "expected 13 · last epoch 13 · 4 engines an epoch", "scheduler pid=501",
                "requested · 4 compares · 0 unequal tensors", "select_experts hooked: no", "Eval after the last step", "15 / 20",
                "both right", "McNemar p", "WITHIN_TOLERANCE", "eval held the engines 89 s", "Convergence of the pair",
                "Steps delayed by an eval (taken out of the steady steps): none"]),
    ("env", ["the timed AKLR-on arm of the pair (12 steps)", "low-frequency, on request", "NOT_RUN",
             "Table B is low-frequency: it is made on request, not by the daily job.", "--stages sweep,e2e,evidence"]),
    ("e2e", []), ("sweep", []), ("runs", []),
])  # fmt: skip
def test_the_page_renders_a_daily_run_with_its_mechanisms_its_eval_and_table_b_not_run(
    daily, tmp_path, tab, shown
):
    text = rendered(tmp_path, (daily.docs / "data.js").read_text(), tab)
    for words in shown:
        assert words in text, (tab, words)
    if tab == "env":
        assert "The profiler window was not captured" not in text  # an empty state, not an error
