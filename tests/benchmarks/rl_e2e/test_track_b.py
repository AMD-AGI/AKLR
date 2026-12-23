# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The planner (plan.py), and the rules of run_track_b.py on made-up inputs: the sweep's merge and board, what the
AKLR-on engines served, the verdict and its fingerprint, the eval hook, the profiler window. The whole job is
test_daily_25step.py's."""

from __future__ import annotations

import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from rl_e2e import plan as planner
from rl_e2e import run_track_b as tb
from rl_e2e.runners import eval_scores_hook, freeze_gc_watch, kineto_window

from tests.benchmarks.rl_e2e.track_b_runs import (
    ALL,
    KERNEL_REF,
    MODEL,
    POINTS,
    REGISTERED,
    ROOT,
    engine_log,
    make_plan,
)

# ------------------------------------------------------------------ the planner


def publish(tmp_path: Path, group: dict, **over) -> list[str]:
    """`--latest` for a latest.json that holds the group."""
    entry = {"run_key": group["run_key"], "complete": True, "verdict": "PASS"} | over
    latest = tmp_path / "latest.json"
    latest.write_text(json.dumps({"schema": planner.LATEST_SCHEMA, "groups": {group["key"]: entry}}))
    return ["--latest", str(latest)]


@pytest.fixture
def recipes(tmp_path, monkeypatch):
    """The recipes in a tree of their own; recipes(file, change) edits one."""
    shutil.copytree(ROOT / "recipes", tmp_path / "bench" / "recipes")
    monkeypatch.setattr(planner, "REPO", tmp_path / "bench")

    def edit(name: str, change) -> None:
        path = tmp_path / "bench" / "recipes" / name
        value = yaml.safe_load(path.read_text())
        change(value)
        path.write_text(json.dumps(value) if path.suffix == ".json" else yaml.safe_dump(value))

    return edit


def test_a_group_published_under_this_run_key_takes_no_gpu(tmp_path, monkeypatch):
    first = make_plan(tmp_path / "first")
    assert (first["status"], first["why"]) == ("planned", "no published result")
    assert first["made"]["run_key"] == first["run_key"] and first["made"]["model_id"] == MODEL
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    again = make_plan(tmp_path / "again", *publish(tmp_path, first))
    assert again["status"] == "skipped" and again["made"] is None
    assert (tmp_path / "output").read_text().splitlines() == ["skipped=true", "matrix=[]"]
    assert make_plan(tmp_path / "forced", *publish(tmp_path, first), "--force")["status"] == "planned"


def test_a_published_run_that_is_not_complete_is_measured_again_and_a_red_one_is_not(tmp_path):
    first = make_plan(tmp_path / "first")
    cut = make_plan(tmp_path / "cut", *publish(tmp_path, first, complete=False))
    assert (cut["status"], cut["why"]) == ("planned", "the published result is not complete")
    assert make_plan(tmp_path / "red", *publish(tmp_path, first, verdict="FAIL"))["status"] == "skipped"


@pytest.mark.parametrize("change", [("--commit", "0" * 40), ("--gpu-runner", "aklr-gpu"), ("--aiter-mode", "image"),
                                    ("--aiter-sha", "b" * 40), ("--seed", "4321")])  # fmt: skip
def test_a_change_in_a_stated_part_measures_the_group_again(tmp_path, change):
    first = make_plan(tmp_path / "first")
    again = make_plan(tmp_path / "again", *publish(tmp_path, first), *change)
    assert (again["status"], again["why"]) == ("planned", "the run key changed")


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("rl_e2e.yaml", lambda c: c["models"][MODEL]["track_b"]["e2e"].update(steps=14)),
        ("rl_e2e.yaml", lambda c: c["models"][MODEL].update(rollout_seed=43)),
        ("rl_e2e.yaml", lambda c: c["models"][MODEL]["weights"].update(revision="other")),
        ("rl_e2e.yaml", lambda c: c.update(image="a/b:c@sha256:" + "0" * 64)),
        ("qwen35_35b_4p4_async.yaml", lambda c: c["miles_args"].update({"--lr": 1e-5})),
        ("sweep_mde_calibration.yaml", lambda c: c["points"]["decode_bs8"].update(sigma_pair_pct=9.9)),
        ("eval_sets/fixed_eval_math500_v2.json", lambda c: c.update(sha256="0" * 64)),
    ],
)
def test_a_change_in_what_the_recipe_names_measures_the_group_again(tmp_path, recipes, name, change):
    first = make_plan(tmp_path / "first")
    recipes(name, lambda value: None)
    assert make_plan(tmp_path / "same")["run_key"] == first["run_key"]
    recipes(name, change)
    assert make_plan(tmp_path / "changed")["run_key"] != first["run_key"]


def test_the_run_key_with_a_part_left_out_is_refused():
    parts = dict.fromkeys(("aklr_sha", "gpu_runner", "miles_image_digest", "aiter_mode", "aiter_sha", "recipe_sha",
                           "model_weights_rev", "dataset_sha"), "x") | {"seed": 1}  # fmt: skip
    assert len(planner.run_key(**parts)) == 64
    with pytest.raises(planner.ConfigError, match="model_weights_rev"):
        planner.run_key(**parts | {"model_weights_rev": None})


def test_a_long_runs_key_holds_what_it_runs_and_not_what_its_verdict_tolerates(tmp_path, recipes):
    def key(name: str, *flags: str) -> str:
        return make_plan(tmp_path / name, "--track", "convergence", *flags)["run_key"]

    first = key("first")
    long_run = lambda c: c["models"][MODEL]["convergence"]  # noqa: E731
    recipes("rl_e2e.yaml", lambda c: long_run(c).update(target_score=0.9, baselines_needed=5))
    assert key("tolerance") == first
    recipes("rl_e2e.yaml", lambda c: long_run(c)["eval"].update(interval=10))
    assert key("interval") != first


def test_a_golden_baselines_key_holds_no_commit_and_a_candidates_does(tmp_path):
    def key(name: str, arm: str, commit: str) -> str:
        return make_plan(tmp_path / name, "--track", "convergence", "--arm", arm, "--commit", commit)[
            "run_key"
        ]

    assert key("off_1", "off", "1" * 40) == key("off_2", "off", "2" * 40)
    assert key("on_1", "on", "1" * 40) != key("on_2", "on", "2" * 40)


@pytest.mark.parametrize(("flags", "said"), [(("--track", "convergence", "--trigger", "schedule"), "by hand alone"),
                                             (("--out", "{first}"), "plan already exists")])  # fmt: skip
def test_a_plan_that_must_not_be_made_is_refused(tmp_path, capsys, flags, said):
    make_plan(tmp_path / "first")
    argv = ["--commit", "c", "--aiter-mode", "stack", "--aiter-sha", "a", "--out", str(tmp_path / "second")]
    assert planner.main([*argv, *(flag.format(first=tmp_path / "first") for flag in flags)]) == 1
    assert said in capsys.readouterr().err


def test_the_miles_recipe_records_the_arguments_the_runner_passes():
    runner = (ROOT / "runners" / "run_miles_grpo.sh").read_text()
    block = runner.split("# miles_args of recipes/qwen35_35b_4p4_async.yaml\n")[1].split('  "${EXTRA[@]}"')[0]
    passed = {}
    for line in block.splitlines():
        flag, _, value = line.strip().partition(" ")
        passed[flag] = value or "True"
    recorded = yaml.safe_load((ROOT / "recipes" / "qwen35_35b_4p4_async.yaml").read_text())["miles_args"]
    as_number = lambda v: float(v) if re.fullmatch(r"[\d.]+(e-?\d+)?", v) else v  # noqa: E731
    assert {k: as_number(v) for k, v in passed.items()} == {k: as_number(str(v)) for k, v in recorded.items()}


# ------------------------------------------------------------------ the sweep


def part(card: int, on_over_off: float = 1.0, **over) -> dict:
    """One card's raw file: one round, the AKLR-on server `on_over_off` times as fast."""
    launches = [{"arm": arm, "ok": True, "invalid_points": {}, "values_tok_s": dict.fromkeys(POINTS, speed)}
                for arm, speed in (("off", 1000.0), ("on", 1000.0 * on_over_off))]  # fmt: skip
    return {"protocol": {"decode_bs": [4, 1], "prefill": [{"name": "prefill_s"}]}, "protocol_id": "p", "arms": {"off": {}, "on": {}},
            "comparisons": [{"role": "global", "reference": "off", "candidate": "on"}],
            "rounds": [{"round": card, "launches": launches}],
            "segments": [{"first_round": card, "rounds": 1, "started": f"T0{card}", "ended": f"T1{card}"}]} | over  # fmt: skip


def judged(
    tmp_path: Path, ratios: list[float], *, asked: int | None = None, codes: dict | None = None
) -> dict:
    """sweep_stage on the cards' merged rounds, sigma 1% a pair."""
    calibration = {
        "protocol_id": "p",
        "floor_pct": 0.5,
        "points": dict.fromkeys(POINTS, {"sigma_pair_pct": 1.0}),
    }
    (tmp_path / "calibration.yaml").write_text(yaml.safe_dump(calibration))
    merged = tb.merge_sweep_parts(
        {card: part(card, r) for card, r in enumerate(ratios)}, asked or len(ratios)
    )
    (tmp_path / "raw.json").write_text(json.dumps(merged))
    result = {"raw": str(tmp_path / "raw.json"), "exit_codes": codes or {}}
    return tb.sweep_stage(result, tmp_path / "calibration.yaml", tmp_path, min_rounds=3)


def test_the_cards_rounds_merge_into_one_run():
    merged = tb.merge_sweep_parts({card: part(card) for card in (2, 0, 3, 1)}, 4)
    assert [(r["round"], r["gpu"]) for r in merged["rounds"]] == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert merged["segments"] == [
        {"first_round": 0, "rounds": 4, "started": "T00", "ended": "T13", "gpus": [0, 1, 2, 3]}
    ]


def test_cards_that_did_not_measure_the_same_thing_fail_the_sweep_and_not_the_job(tmp_path, monkeypatch):
    def commands(_ctx: dict) -> list[dict]:
        made = []
        for card in (0, 1):
            written = tmp_path / f"part_{card}.json"
            written.write_text(json.dumps(part(card, protocol_id=f"p{card}")))
            made.append({"card": card, "cmd": ["true"], "env": {}, "work": tmp_path / f"work_{card}",
                         "log": tmp_path / "sweep" / f"{card}.log", "part": written})  # fmt: skip
        return made

    monkeypatch.setattr(tb, "sweep_commands", commands)
    result = tb.run_sweep({"out": str(tmp_path), "aiter_jit_dir": None})
    stage = tb.sweep_stage(result, "", tmp_path, min_rounds=1)
    assert stage["state"] == "FAIL" and "protocol_id" in stage["why"]


@pytest.mark.parametrize(
    ("ratios", "board", "state"),
    [
        ([1.05, 1.06, 1.05, 1.06], "GAIN_CONFIRMED", tb.PASS),
        ([1.0, 1.001, 0.999, 1.0], "INCONCLUSIVE", tb.PASS),
        ([0.95, 0.94, 0.95, 0.94], "REGRESSION", tb.FAIL),
    ],
)
def test_only_a_regression_fails_the_sweep(tmp_path, ratios, board, state):
    stage = judged(tmp_path, ratios)
    assert (stage["board"]["state"], stage["state"]) == (board, state)
    alerts = [alert["point"] for alert in stage["board"]["alerts"]]
    assert sorted(alerts) == (sorted(POINTS) if board == "REGRESSION" else [])


@pytest.mark.parametrize(
    "broken", [{"asked": 5}, {"codes": {"2": 1}}], ids=["a card left no file", "a runner failed"]
)
def test_a_sweep_that_is_not_whole_is_no_measurement(tmp_path, broken):
    stage = judged(tmp_path, [1.05] * 4, **broken)
    assert (stage["board"]["state"], stage["state"]) == ("INVALID", tb.FAIL)


# ------------------------------------------------------------------ what the AKLR-on engines served


def served_of(checkout: str, log: str, *, registered=REGISTERED, mode: str = "stack", **asked) -> dict:
    return tb.judge_served(log, log, registered, {"aiter_mode": mode, "aklr_root": checkout}, **asked)


HOLD = {"sweep": {"state": tb.PASS, "why": ""}, "e2e": {"state": tb.PASS, "why": ""}}
DAILY = ["sweep", "e2e"]


@pytest.mark.parametrize(
    ("served", "asked", "state", "verdict"),
    [
        (ALL, {}, "SERVED", tb.PASS),
        (ALL | {504: ()}, {}, "PARTIAL", tb.PASS),
        ({}, {}, "NO_TARGET_SERVED", tb.INVALID_NO_TARGET),
        (ALL, {"registered": None}, "NOT_JUDGED", tb.INCOMPLETE),
        (ALL, {"registered": []}, "UNREGISTERED_SERVED", tb.FAIL),
        ({}, {"registered": []}, "NOTHING_REGISTERED", tb.PASS),
    ],
)
def test_what_the_engines_served_decides_a_run_whose_stages_hold(checkout, served, asked, state, verdict):
    found = served_of(checkout, engine_log(served), **asked)
    assert found["state"] == state and found["startup_guard"] == {"pass": True, "errors": []}
    decided, reasons = tb.decide(HOLD, found, DAILY)
    assert decided == verdict and bool(reasons) == (verdict != tb.PASS)


def test_registrations_the_checkout_no_longer_qualifies_fail_the_run(checkout):
    (schema,) = Path(checkout).rglob("*.json")
    schema.write_text(schema.read_text().replace('"passed"', '"failed"'))
    found = served_of(checkout, engine_log(ALL))
    assert found["state"] == "NOTHING_QUALIFIED" and tb.decide(HOLD, found, DAILY)[0] == tb.FAIL


def test_an_engine_guard_that_does_not_hold_fails_a_run_that_served_everything(checkout):
    found = served_of(checkout, engine_log(ALL, provider=False))
    assert found["state"] == "SERVED" and not found["startup_guard"]["pass"]
    verdict, (reason,) = tb.decide(HOLD, found, DAILY)
    assert verdict == tb.FAIL and "engine guard" in reason
    prints = tb.fingerprint({**HOLD, "e2e": {**HOLD["e2e"], "g3": None}}, found, tb.table_a(""))
    assert len(prints["provider_errors"]) == 4 and not prints["hook_errors"]


def test_table_a_lists_each_distinct_call_once_with_its_schedulers():
    table = tb.table_a(engine_log(ALL | {504: ()}))
    assert table["contracts"] == [{"contract": "gemm@1.0", "served_points": 4, "fallback_points": 1, "kernels": [KERNEL_REF],
                                   "reasons": ["no_workload"]}]  # fmt: skip
    assert sorted(row["schedulers"] for row in table["ops"]) == [3, 3, 3, 3, 4]
    (route,) = table["routes"]
    assert (route["result"], route["reason"], route["schedulers"]) == ("fallback", "no_workload", 4)


# ------------------------------------------------------------------ the verdict


SERVED = {
    "state": "SERVED",
    "startup_guard": {"pass": True, "errors": []},
    "expected_ops": {"problems": []},
    "qualified": 4,
}


@pytest.mark.parametrize(
    ("sweep", "e2e", "verdict"),
    [
        (tb.PASS, tb.PASS, tb.PASS),
        (tb.FAIL, tb.PASS, tb.FAIL),
        (tb.PASS, tb.INCOMPLETE, tb.INCOMPLETE),
        (tb.FAIL, tb.INCOMPLETE, tb.FAIL),
    ],
)
def test_a_failed_stage_comes_before_an_unfinished_one_and_the_evidence_run_gates_nothing(
    sweep, e2e, verdict
):
    stages = {"sweep": {"state": sweep, "why": "w"}, "e2e": {"state": e2e, "why": "w"}, "evidence": {"state": "NOT_CAPTURED", "why": "w"}}  # fmt: skip
    assert tb.decide(stages, SERVED, [*DAILY, "evidence"])[0] == verdict


def test_an_arm_that_served_nothing_registered_makes_a_red_run_invalid(checkout):
    stages = {**HOLD, "sweep": {"state": tb.FAIL, "why": "REGRESSION"}}
    assert tb.decide(stages, served_of(checkout, engine_log({})), DAILY)[0] == tb.INVALID_NO_TARGET


@pytest.mark.parametrize(
    ("verdict", "state", "publish", "why"),
    [
        (tb.PASS, "SERVED", True, None),
        (tb.FAIL, "SERVED", True, None),
        (tb.PASS, "SERVED", False, "re-test"),
        (tb.INVALID_NO_TARGET, "NO_TARGET_SERVED", True, tb.INVALID_NO_TARGET),
        (tb.INCOMPLETE, "NOT_JUDGED", True, "NOT_JUDGED"),
    ],
)
def test_a_gain_card_needs_an_arm_shown_to_have_served_and_a_run_that_is_no_retest(
    verdict, state, publish, why
):
    blocked = tb.gain_card_blocked_because(verdict, {"state": state}, publish)
    assert blocked is None if why is None else why in blocked


TOLD = {"signal": 15, "source": "this process was sent SIGTERM"}


@pytest.mark.parametrize(
    ("rc", "termination", "state"),
    [
        (-15, TOLD, tb.INCOMPLETE),
        (137, TOLD, tb.INCOMPLETE),
        (-15, None, tb.FAIL),  # the kernel's out-of-memory killer sends one too
        (-11, TOLD, tb.FAIL),
        (134, TOLD, tb.FAIL),
        (1, TOLD, tb.FAIL),
    ],
)
def test_a_killed_arm_is_a_cut_pair_only_where_the_job_was_told_to_stop(rc, termination, state):
    g3 = {"state": "FAIL", "failed_checks": ["1_both_runs_finished"]}
    stage = tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 0}, "on": {"rc": rc}}}, termination)
    assert stage["state"] == state and ("cut_short" in stage) == (state == tb.INCOMPLETE)


@pytest.mark.parametrize(("g3", "state"), [(None, tb.FAIL), ({"state": "INSUFFICIENT_STEADY_STEPS"}, tb.INCOMPLETE),
                                           ({"state": "FAIL", "failed_checks": ["x"]}, tb.FAIL),
                                           ({"state": "PASS", "regime": "rollout_bound"}, tb.PASS)])  # fmt: skip
def test_the_pairs_state_is_g3s(g3, state):
    assert tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 0}, "on": {"rc": 0}}})["state"] == state


def test_a_failed_run_is_named_in_the_terms_triage_ranks_by(checkout):
    checks = {
        "4_convergence_risk_screen": {"failed": ["train_rollout_kl"], "metrics": {"train_rollout_kl": {"off": 0.00024, "on": 0.0004, "limits": {"on_max": 0.0003}}}},
        "6_e2e_no_regression": {"off": 1350.0, "on": 1290.0, "delta_pct": -4.4, "limits": {"delta_pct_min": -3.0}},
        "7_rollout_peak_hbm": {"stat": "p95", "off": 240.0, "on": 250.0, "limits": {"delta_gib_max": 4.0}},
        "9_weight_update_equal": {},
        "11_final_eval": {"delta": 0.05, "why": "worse", "arms": {"off": {"accuracy": 0.9}, "on": {"accuracy": 0.7}}},
        "12_tail_window": {"failed": ["reward"], "metrics": {"reward": {"off_mean": 0.3, "on_mean": 0.2, "limits": "l"}}},
    }  # fmt: skip
    board = {
        "alerts": [{"point": "decode_bs8", "delta_pct": -4.0, "ci_hi_pct": -1.0, "mde_pct": 2.2}],
        "problems": [],
    }
    stages = {"sweep": {"state": tb.FAIL, "why": "REGRESSION", "board": board},
              "e2e": {"state": tb.FAIL, "g3": {"state": "FAIL", "failed_checks": list(checks), "checks": checks}}}  # fmt: skip
    prints = tb.fingerprint(stages, served_of(checkout, engine_log(ALL)), tb.table_a(engine_log(ALL)))
    assert prints["failed_legs"] == ["e2e", "sweep"]
    assert prints["failed_checks"] == sorted(f"e2e:{name}" for name in checks)
    assert prints["weight_update_errors"] == ["e2e:9_weight_update_equal"]
    assert [(m["metric"], m["by_step"].get("on")) for m in prints["metrics_out_of_line"]] == [
        ("rollout tok/s at decode_bs8", None), ("train_rollout_kl", 0.0004), ("E2E tok/GPU/s", 1290.0), ("rollout HBM (p95)", 250.0),
        ("eval after the last step", 0.7), ("reward of the last steps", 0.2)]  # fmt: skip
    assert prints["served_by_failed_legs"] == [{"contract": "gemm@1.0", "kernel_refs": [KERNEL_REF]}]


def test_the_jobs_utilization_is_the_mean_of_the_loggers_minutes_whole_and_by_stage(tmp_path):
    log = tmp_path / "gpu_util.log"
    log.write_text(
        "1000 0.0 0 0\n1060 40.0 40 40\n1120 60.0 60 60\n1180 80.0 100 60\nmean GPU use 45.0% over 4 min\n"
    )
    util = tb.gpu_util(log, {"sweep": (1050, 1070), "e2e": (1100, 1130)})
    assert (util["minutes"], util["cards"], util["mean_pct_so_far"]) == (4, 2, 45.0)
    assert util["by_stage"] == {
        "sweep": {"mean_pct": 50.0, "minutes": 2},
        "e2e": {"mean_pct": 70.0, "minutes": 2},
    }
    assert util["logger_final_line"] == "mean GPU use 45.0% over 4 min"


# ------------------------------------------------------------------ one Miles run's records


def test_the_eval_hook_writes_every_samples_score_and_never_stops_the_run(tmp_path, monkeypatch):
    path = tmp_path / "scores.jsonl"
    monkeypatch.setenv("RL_EVAL_SCORES_FILE", str(path))
    samples = [SimpleNamespace(index=i, response_length=50 + i) for i in range(4)]
    data = {
        "aime2024": {
            "rewards": [1, 0, None, True],
            "truncated": [False, True, False, False],
            "samples": samples,
        }
    }
    args = SimpleNamespace(n_samples_per_eval_prompt=2)
    assert eval_scores_hook.log_eval_scores(24, args, data, {}) is False
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["index"], r["problem"], r["reward"], r["truncated"]) for r in rows] == [
        (0, 0, 1, False), (1, 0, 0, True), (2, 1, None, False), (3, 1, 1, False)]  # fmt: skip
    assert tb.eval_summary(path) == {
        "24": {"aime2024": {"n": 4, "correct": 2, "no_reward": 1, "accuracy": 0.5}}
    }
    monkeypatch.setenv("RL_EVAL_SCORES_FILE", str(tmp_path))
    assert eval_scores_hook.log_eval_scores(25, args, data, {}) is False


@pytest.mark.parametrize(("said", "match"), [("True", True), ("False", False), (None, False)])
def test_the_data_order_on_record_is_the_one_miles_took(said, match):
    log = "(x pid=1)   rollout_seed .......... 42\n(x pid=1)   seed ........ 1234\n(x pid=1)   eval_seed ..... 7\n"
    order = tb.data_order_of(
        {"rollout_seed": 42, "seed": 1234}, log + (f"  rollout_shuffle .... {said}\n" if said else "")
    )
    assert order["effective"] == {
        "rollout_shuffle": json.loads(said.lower()) if said else None,
        "rollout_seed": 42,
        "seed": 1234,
    }
    assert order["match"] is match


@pytest.mark.parametrize(
    "change",
    [("--seed", "2345", "--track", "convergence"), ("--commit", "d" * 40), ("--aiter-sha", "b" * 40)],
)
def test_a_plan_of_another_run_is_refused(tmp_path, change):
    args = SimpleNamespace(plan=None, model_id=MODEL, aiter_mode="stack", aiter_sha="a" * 40,
                           image_digest=make_plan(tmp_path / "own")["made"]["image"]["digest"])  # fmt: skip
    assert tb.plan_of(args, track="track_b", said={}) == {}
    args.plan = next((tmp_path / "own").rglob("plan.json"))
    assert tb.plan_of(args, track="track_b", said={"aklr_sha": "c" * 40})["run_key_parts"]["seed"] == 1234
    make_plan(tmp_path / "other", *change)
    args.plan = next((tmp_path / "other").rglob("plan.json"))
    with pytest.raises(tb.ConfigError, match="not this run's"):
        tb.plan_of(args, track="track_b", said={"aklr_sha": "c" * 40})


# ------------------------------------------------------------------ the engines of a run in flight


def step_lines(waits: dict[int, float], *, queue: int | None = None, running: bool = False) -> str:
    """Train steps with the wait for each one's batch; `running`: the last one has not ended."""
    lines = []
    for step, wait in waits.items():
        head = f"[2026-12-20 10:{step:02d}:00.000 rollout_executor]"
        lines.append(f"(x pid=7) {head} metrics.py:120 - perf {step}: {{'perf/rollout_time': {wait}}}")
        if queue is not None:
            lines.append(
                f"(x pid=7) {head} log_utils.py:60 - rollout {step}: {{'rollout/fully_async/queue_size': {queue}}}"
            )
        lines.append(
            f"(y pid=9) [2026-12-20 10:{step:02d}:30.000 actor] perf.py:64 - perf {step}: {{'perf/step_time': 90.0}}"
        )
    return "\n".join(lines[:-1] if running else lines) + "\n"


def test_the_engines_are_read_from_miless_launch_lines():
    log = ("(CommandActor pid=1) python3 -m sglang.launch_server --model-path /m --host 192.0.2.1 --port 20000\n"
           "(CommandActor pid=2) python3 -m sglang.launch_server --port 20001 --host 192.0.2.1 --tp-size 1\n") * 2  # fmt: skip
    assert freeze_gc_watch.engines_of(log) == [("192.0.2.1", 20000), ("192.0.2.1", 20001)]


def test_an_engines_gc_is_frozen_once_it_is_ready(tmp_path, monkeypatch):
    asked = []

    class Engine(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(200 if len(asked) > 1 else 503)
            self.end_headers()

        def do_POST(self):
            asked.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Engine) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        (tmp_path / "run.log").write_text(
            f"sglang.launch_server --host 127.0.0.1 --port {server.server_port}\n"
        )
        monkeypatch.setattr(freeze_gc_watch, "ENGINES", 1)
        monkeypatch.setattr(freeze_gc_watch, "POLL_S", 0.01)
        monkeypatch.setattr(
            "sys.argv", ["w", "--log", str(tmp_path / "run.log"), "--out", str(tmp_path / "gc.jsonl")]
        )
        assert freeze_gc_watch.main() == 0
        server.shutdown()
    assert asked == ["/health", "/health", "/freeze_gc"]
    assert json.loads((tmp_path / "gc.jsonl").read_text())["freeze_gc_status"] == 200


@pytest.mark.parametrize(
    ("waits", "running", "steady"),
    [
        ({0: 98.0, 1: 0.002, 2: 0.002, 3: 31.0}, True, True),
        (
            {0: 98.0, 1: 0.002, 2: 0.002, 3: 31.0},
            False,
            False,
        ),  # its batch is trained on: the next may be a backlog
        ({0: 98.0, 1: 0.002, 2: 0.002, 3: 0.002}, True, False),
        ({0: 98.0, 1: 31.0}, True, False),  # still within the cold start
    ],
)
def test_the_profiler_window_opens_in_a_step_that_waited_for_its_batch(waits, running, steady):
    assert kineto_window.steady_now(step_lines(waits, running=running)) is steady


def test_a_run_that_reached_no_steady_step_has_no_window_and_says_so(tmp_path):
    (tmp_path / "run.log").write_text(
        "sglang.launch_server --host 127.0.0.1 --port 1\n" + step_lines({0: 98.0, 1: 0.002, 2: 0.002})
    )
    (tmp_path / "ended").touch()
    flags = {"--log": "run.log", "--trace-dir": "traces", "--summary-out": "k.json", "--stop-file": "ended"}
    assert kineto_window.main([x for flag, name in flags.items() for x in (flag, str(tmp_path / name))]) == 1
    summary = json.loads((tmp_path / "k.json").read_text())
    assert (summary["status"], summary["steps_that_waited"]) == ("NO_STEADY_STEP", [0])


@pytest.mark.parametrize(
    ("waits", "queue", "sample"),
    [
        ({0: 98.0, 1: 0.002, 2: 0.002, 3: 0.002}, 6, "cold_start_diagnostic"),
        ({0: 98.0, 1: 0.002, 2: 0.002, 3: 31.0}, None, "steady_state"),
        (
            {0: 98.0} | dict.fromkeys(range(1, 8), 0.002),
            16,
            "steady_state",
        ),  # the buffer is full: train-bound
    ],
)
def test_a_window_is_a_steady_sample_only_in_a_step_g3_calls_steady(tmp_path, waits, queue, sample):
    (tmp_path / "run.log").write_text(step_lines(waits, queue=queue))
    table = tb.table_b_of({"status": "CAPTURED", "window_in_step": 3}, tmp_path / "run.log", 3)
    assert (table["sample"], table["steady"]) == (sample, sample == "steady_state")
