# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Daily Track B on a CPU: the planner's run key and its skip (rl_e2e/plan.py), the sweep a round a card and its
daily reading, the A/A comparison, what the AKLR-on engines served and the verdict that follows
(rl_e2e/run_track_b.py), what is published and what is not (rl_e2e/report.py), the manifest against its schema,
the eval-score hook and the Kineto window. The whole run goes through tests/benchmarks/rl_e2e/fakes: an SGLang server that sleeps as
a decode batch would, and a stand-in for the Miles runner that leaves the 2026-12-16 G3 pair's logs.

    python3 -m pytest tests/benchmarks/rl_e2e/test_track_b.py -q
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from rl_e2e import plan as planner
from rl_e2e import report, triage
from rl_e2e import run_track_b as tb
from rl_e2e.gates import sweep_verdict as sv
from rl_e2e.runners import rollout_sweep_abba as sweep_runner

from tests.benchmarks.rl_e2e.track_b_runs import (
    AKLR_ROOT,
    ALL,
    CAL,
    CONFIG,
    DIGEST,
    FIXTURE,
    FORBIDDEN,
    GEMM_KERNEL,
    GEMM_SCHEMA,
    HEADLESS,
    POINTS,
    REGISTERED,
    ROOT,
    SHA,
    SWEEP,
    aa_raw,
    copied_recipes,
    ctx,
    cut_run,
    dry_run,
    engine_log,
    evidence_log,
    group,
    judged_board,
    kernel_ref,
    make_plan,
    part,
    plan_args,
    plan_file,
    publish,
    reread,
    run_track_b,
    served_of,
    stub_config,
)


def test_the_run_key_is_a_digest_of_its_nine_parts_and_each_part_changes_it():
    parts = {"aklr_sha": SHA, "gpu_runner": "aklr-safe", "miles_image_digest": DIGEST, "aiter_mode": "stack",
             "aiter_sha": "1bba3f6f", "recipe_sha": "r", "model_weights_rev": "w", "dataset_sha": "d", "seed": 1234}  # fmt: skip
    assert tuple(parts) == planner.RUN_KEY_PARTS
    key = planner.run_key(**parts)
    assert len(key) == 64 and key == planner.run_key(**parts)
    for name in parts:
        changed = parts | {name: 4321 if name == "seed" else parts[name] + "x"}
        assert planner.run_key(**changed) != key, name
    for name in parts:
        with pytest.raises(planner.ConfigError, match=name):
            planner.run_key(**(parts | {name: None}))


def test_a_group_whose_published_run_key_is_this_one_takes_no_gpu(tmp_path):
    first = make_plan(tmp_path)
    assert group(first)["status"] == "planned" and group(first)["why"] == "no published result"
    assert group(first, "qwen38-next")["status"] == "disabled"
    plan = json.loads((Path(tmp_path / "plan_0") / group(first)["plan"]).read_text())
    assert plan["run_key"] == group(first)["run_key"] and set(plan["run_key_parts"]) == set(
        planner.RUN_KEY_PARTS
    )
    assert plan["run_key_parts"]["model_weights_rev"] == "59d61f3ce65a6d9863b86d2e96597125219dc754"
    assert plan["schemas"] == "committed"
    publish(tmp_path, first)
    again = make_plan(tmp_path)
    assert group(again)["status"] == "skipped" and group(again)["run_key"] == group(first)["run_key"]
    assert "plan" not in group(again) and group(again)["published"]["run_id"] == "r1"
    assert not any(g["status"] == "planned" for g in again["groups"])  # nothing to measure: 0 GPU


@pytest.mark.parametrize("change", [
    {"--commit": "0" * 40}, {"--gpu-runner": "aklr-gpu"}, {"--image-digest": "sha256:other"},
    {"--aiter-mode": "image"}, {"--aiter-sha": "581579ab"}, {"--seed": "4321"},
])  # fmt: skip
def test_a_change_in_any_part_measures_the_group_again(tmp_path, change):
    first = make_plan(tmp_path)
    publish(tmp_path, first)
    again = make_plan(tmp_path, **change)
    assert group(again)["status"] == "planned" and group(again)["why"] == "the run key changed"
    assert group(again)["run_key"] != group(first)["run_key"]


def test_a_recipe_or_a_calibration_that_changed_measures_again_and_force_always_does(tmp_path):
    first = make_plan(tmp_path)
    publish(tmp_path, first)
    repo = copied_recipes(tmp_path)
    same = make_plan(tmp_path, **{"--config": str(repo / "recipes" / "rl_e2e.yaml"), "--repo": str(repo)})
    assert group(same)["status"] == "skipped"  # the same files elsewhere are the same recipe
    calibration = yaml.safe_load((repo / "recipes" / "sweep_mde_calibration.yaml").read_text())
    calibration["points"]["decode_bs8"]["sigma_pair_pct"] = 9.9
    (repo / "recipes" / "sweep_mde_calibration.yaml").write_text(yaml.safe_dump(calibration))
    changed = make_plan(tmp_path, **{"--config": str(repo / "recipes" / "rl_e2e.yaml"), "--repo": str(repo)})
    assert group(changed)["status"] == "planned"
    config = yaml.safe_load((repo / "recipes" / "rl_e2e.yaml").read_text())
    config["models"]["qwen35-35b-a3b"]["track_b"]["e2e"]["steps"] = 14
    (repo / "recipes" / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    assert (
        group(
            make_plan(tmp_path, **{"--config": str(repo / "recipes" / "rl_e2e.yaml"), "--repo": str(repo)})
        )["status"]
        == "planned"
    )
    forced = make_plan(tmp_path, "--force")
    assert group(forced)["status"] == "planned" and group(forced)["why"] == "forced"


def test_the_long_runs_verdict_settings_are_not_part_of_its_run_key(tmp_path):
    first = make_plan(tmp_path, **{"--track": "convergence"})
    repo = tmp_path / "repo"
    (repo / "recipes" / "eval_sets").mkdir(parents=True)
    for name in (
        "rl_e2e.yaml",
        "qwen35_35b_4p4_async.yaml",
        "sweep_mde_calibration.yaml",
        "eval_sets/fixed_eval_v1.json",
    ):
        (repo / "recipes" / name).write_text((ROOT / "recipes" / name).read_text())
    config = yaml.safe_load((repo / "recipes" / "rl_e2e.yaml").read_text())
    long_run = config["models"]["qwen35-35b-a3b"]["convergence"]
    long_run.update(target_score=0.9, delta_biz={"eval": 0.01, "reward": 0.01}, baselines_needed=5)
    (repo / "recipes" / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    where = {"--track": "convergence", "--config": str(repo / "recipes" / "rl_e2e.yaml"), "--repo": str(repo)}
    assert group(make_plan(tmp_path, **where))["run_key"] == group(first)["run_key"]
    long_run["steps"] = 100
    (repo / "recipes" / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    assert group(make_plan(tmp_path, **where))["run_key"] != group(first)["run_key"]
    long_run["steps"], long_run["eval"]["interval"] = 50, 10
    (repo / "recipes" / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    assert group(make_plan(tmp_path, **where))["run_key"] != group(first)["run_key"]


def test_a_published_result_that_is_not_complete_is_measured_again(tmp_path):
    first = make_plan(tmp_path)
    publish(tmp_path, first, complete=False)
    again = make_plan(tmp_path)
    assert (
        group(again)["status"] == "planned" and group(again)["why"] == "the published result is not complete"
    )
    publish(
        tmp_path, first, verdict="FAIL"
    )  # a red run that ran to its verdict is complete: the same key is red again
    assert group(make_plan(tmp_path))["status"] == "skipped"


def test_the_two_tracks_have_keys_of_their_own_and_a_plan_is_not_overwritten(tmp_path):
    daily = make_plan(tmp_path)
    weekly = make_plan(tmp_path, **{"--track": "convergence"})
    assert (
        group(weekly)["key"].endswith("/convergence/off")
        and group(weekly)["run_key"] != group(daily)["run_key"]
    )
    # a golden baseline and a candidate of the same seed are two measurements: the baseline's key holds no AKLR commit
    candidate = make_plan(tmp_path, **{"--track": "convergence", "--arm": "on"})
    assert (
        group(candidate)["key"].endswith("/convergence/on")
        and group(candidate)["run_key"] != group(weekly)["run_key"]
    )
    moved = make_plan(tmp_path, **{"--track": "convergence", "--commit": "1" * 40})
    assert group(moved)["run_key"] == group(weekly)["run_key"]
    assert (
        group(make_plan(tmp_path, **{"--track": "convergence", "--arm": "on", "--commit": "1" * 40}))[
            "run_key"
        ]
        != group(candidate)["run_key"]
    )
    assert (
        planner.main(plan_args(tmp_path, **{"--out": str(tmp_path / "plan_0")})) == 1
    )  # a fresh directory each time
    assert planner.main(plan_args(tmp_path, **{"--models": "no-such-model"})) == 1


def test_the_workflows_outputs_say_whether_anything_is_planned(tmp_path, monkeypatch):
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    first = make_plan(tmp_path)
    assert "skipped=false" in output.read_text() and '"model":"qwen35-35b-a3b"' in output.read_text()
    publish(tmp_path, first)
    output.write_text("")
    make_plan(tmp_path)
    assert output.read_text().splitlines() == ["skipped=true", "matrix=[]"]


def test_the_sweep_runs_a_round_a_card_on_eight_four_or_one():
    eight = tb.sweep_layout(8, list(range(8)), SWEEP)
    assert (eight["cards"], eight["rounds"], eight["free"]) == (list(range(8)), 8, [])
    four = tb.sweep_layout(4, list(range(8)), SWEEP)
    assert (four["cards"], four["rounds"], four["free"]) == ([0, 1, 2, 3], 4, [4, 5, 6, 7])
    one = tb.sweep_layout(1, [5], SWEEP)
    assert (one["cards"], one["rounds_per_card"], one["rounds"]) == ([5], 4, 4)
    with pytest.raises(tb.ConfigError):
        tb.sweep_layout(2, list(range(8)), SWEEP)
    with pytest.raises(tb.ConfigError):
        tb.sweep_layout(8, [0, 1, 2, 3], SWEEP)
    with pytest.raises(tb.ConfigError, match="needs 3"):
        tb.sweep_layout(1, [0], SWEEP | {"rounds_serial": 2})


def test_each_card_gets_its_own_rounds_port_directories_and_jit_copy(tmp_path):
    commands = tb.sweep_commands("sweep", tb.sweep_layout(4, list(range(8)), SWEEP), ["off:off", "on:on,aklr_src=/a"],
                                 ["global:off:on"], ctx(tmp_path))  # fmt: skip
    assert [c["gpu"] for c in commands] == [0, 1, 2, 3]
    for position, command in enumerate(commands):
        cmd = command["cmd"]
        value = lambda flag, cmd=cmd: cmd[cmd.index(flag) + 1]  # noqa: E731
        assert (value("--gpu"), value("--first-round"), value("--rounds"), value("--port")) == (
            str(position),
            str(position),
            "1",
            str(31000 + position),
        )
        assert value("--site") == "/stack" and command["env"]["SGLANG_PLUGINS_BASE"] == "sgl_amd_mono"
        assert command["env"]["AITER_JIT_DIR"] == f"{tmp_path}/work/sweep_gpu{position}/aiter_jit"
    assert (
        len({c["part"] for c in commands} | {c["log"] for c in commands} | {c["work"] for c in commands})
        == 12
    )
    serial = tb.sweep_commands(
        "sweep", tb.sweep_layout(1, [0], SWEEP), ["off:off"], [], ctx(tmp_path, aiter_jit_dir=None)
    )
    assert (
        serial[0]["cmd"][serial[0]["cmd"].index("--rounds") + 1] == "4"
        and "AITER_JIT_DIR" not in serial[0]["env"]
    )


def test_the_order_of_a_rounds_arms_alternates_from_card_to_card():
    orders = [sweep_runner.round_order(["off", "on"], card) for card in range(8)]
    assert orders[:4] == [["off", "on"], ["on", "off"], ["on", "off"], ["off", "on"]]
    assert sum(order[0] == "off" for order in orders) == 4  # each arm first on half the cards


def test_the_cards_files_merge_into_one_run_of_one_segment_with_each_rounds_card():
    merged = tb.merge_sweep_parts([part(card) for card in (2, 0, 3, 1)], asked=4)
    assert [r["round"] for r in merged["rounds"]] == [0, 1, 2, 3] and [
        r["gpu"] for r in merged["rounds"]
    ] == [0, 1, 2, 3]
    (segment,) = merged["segments"]
    assert (segment["first_round"], segment["rounds"], segment["parallel"]) == (0, 4, True)
    assert segment["started"] == "2026-12-20T10:00:00Z" and segment["ended"] == "2026-12-20T10:07:03Z"
    assert sv.incomplete(merged, merged["comparisons"]) == []
    verdict = sv.judge(merged, CAL, dashboard=True)
    assert (
        verdict["retests_done"] == 0 and verdict["outcome"] == "inconclusive"
    )  # one segment: no re-test is asked for


@pytest.mark.parametrize(("change", "said"), [
    ({"protocol_id": "q"}, "protocol_id"), ({"corpus_sha256": "other"}, "corpus_sha256"),
    ({"fingerprint": "g"}, "fingerprint"), ({"arm_identity": {"off": {}, "on": {"aklr_head": "x"}}}, "arm_identity"),
    ({"model": "another"}, "model"),
])  # fmt: skip
def test_cards_that_did_not_measure_the_same_thing_do_not_merge(change, said):
    with pytest.raises(ValueError, match=said):
        tb.merge_sweep_parts([part(0), part(1, **change)])


def test_a_round_twice_or_a_card_that_reran_does_not_merge_and_a_missing_card_leaves_the_run_incomplete():
    with pytest.raises(ValueError, match="round 0 is in part 0 and in part 1"):
        tb.merge_sweep_parts([part(0), part(0)])
    with pytest.raises(ValueError, match="re-ran rounds"):
        tb.merge_sweep_parts([part(0), part(1, rounds_rerun=[{"round": 1}])])
    with pytest.raises(ValueError):
        tb.merge_sweep_parts([])
    three = tb.merge_sweep_parts([part(0), part(1), part(3)], asked=4)  # card 2 wrote nothing
    assert any(
        "rounds [2] were asked for" in problem for problem in sv.incomplete(three, three["comparisons"])
    )
    assert sv.judge(three, CAL, dashboard=True)["outcome"] == "invalid"


def test_the_daily_board_shows_every_point_alarms_on_a_regression_and_asks_for_no_retest():
    verdict, board = judged_board([1.05, 1.06, 1.05, 1.06])
    assert board["state"] == "GAIN_CONFIRMED" and board["gained"] == sorted(POINTS) and not board["alerts"]
    assert verdict["mode"] == "dashboard" and verdict["outcome"] == "pass"
    verdict, board = judged_board([1.0, 1.001, 0.999, 1.0])
    assert (board["state"], verdict["outcome"], verdict["needs_retest"]) == (
        "INCONCLUSIVE",
        "inconclusive",
        False,
    )
    assert board["inconclusive"] == sorted(POINTS) and all(
        p["ci_lo_pct"] <= 0 <= p["ci_hi_pct"] for p in board["points"].values()
    )
    verdict, board = judged_board([0.95, 0.94, 0.95, 0.94])
    assert board["state"] == "REGRESSION" and [a["point"] for a in board["alerts"]] == list(POINTS)
    assert all(a["ci_hi_pct"] < 0 and a["delta_pct"] < -a["mde_pct"] for a in board["alerts"])
    assert verdict["outcome"] == "regression" and verdict["needs_retest"] is False


def test_the_gate_reading_still_asks_for_its_retest_and_g3_takes_the_daily_verdict_as_final(tmp_path):
    from rl_e2e.gates import g3_verdict

    raw = tb.merge_sweep_parts([part(card, 1.0005 if card % 2 else 0.9995) for card in range(4)], asked=4)
    assert sv.judge(raw, CAL)["outcome"] == "retest"  # the gate's reading is unchanged
    daily = sv.judge(raw, CAL, dashboard=True)
    path = tmp_path / "sweep_verdict.json"
    path.write_text(json.dumps(daily))
    ruler = g3_verdict.ruler_a(str(path))
    assert (
        ruler["state"] == "INCONCLUSIVE"
    )  # not NOT_FINAL: G3 does not fail on a ruler that was read to its end


def test_a_server_that_failed_or_a_runner_that_ended_nonzero_leaves_no_board(tmp_path):
    verdict, board = judged_board([1.05, 1.05, 1.05, 1.05], ok=False)
    assert board["state"] == "INVALID" and verdict["outcome"] == "invalid"
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(tb.merge_sweep_parts([part(c, 1.05) for c in range(4)], asked=4)))
    cal = tmp_path / "cal.yaml"
    cal.write_text(yaml.safe_dump(CAL))
    result = {
        "raw": str(raw),
        "exit_codes": {"0": 0, "1": 0, "2": 1, "3": 0},
        "cards": [0, 1, 2, 3],
        "wall_s": 1.0,
    }
    stage = tb.sweep_stage(result, str(cal), tmp_path, min_rounds=3)
    assert stage["state"] == tb.FAIL and "not a valid measurement" in stage["why"]
    stage = tb.sweep_stage(
        result | {"exit_codes": dict.fromkeys("0123", 0)}, str(cal), tmp_path, min_rounds=3
    )
    assert stage["state"] == tb.PASS and stage["board"]["state"] == "GAIN_CONFIRMED"
    assert (
        tb.sweep_stage(
            {"raw": None, "error": "no card wrote a raw file", "exit_codes": {}},
            str(cal),
            tmp_path,
            min_rounds=3,
        )["state"]
        == tb.FAIL
    )


def test_an_aa_run_of_the_calibrations_own_noise_recommends_no_update():
    compared = tb.aa_compare(aa_raw([1.0, -1.0, 0.9, -0.9, 1.1, -1.1, 0.8, -0.8]), CAL)
    assert (
        compared["update_recommended"] is False
        and compared["reasons"] == []
        and compared["same_protocol"] is True
    )
    row = compared["points"]["decode_bs4"]
    assert (
        row["new_sigma_pct"] == pytest.approx(0.96, abs=0.01)
        and row["within_band"] is True
        and row["new_n_pairs"] == 8
    )
    assert row["band_95"] == [0.522, 1.480] and row["new_bias_ci_holds_zero"] is True
    assert compared["new_calibration"]["points"]["decode_bs4"]["sigma_pair_pct"] == row["new_sigma_pct"]
    assert compared["false_positives_under_committed"] == []


def test_noise_beyond_the_calibrations_band_or_a_false_positive_recommends_an_update():
    noisy = tb.aa_compare(aa_raw([3.0, -3.0, 2.9, -2.9, 3.1, -3.1, 2.8, -2.8]), CAL)
    assert noisy["update_recommended"] is True and noisy["sigma_outside_band"] == list(POINTS)
    assert noisy["points"]["prefill_s"]["ratio_new_over_committed"] == pytest.approx(2.95, abs=0.05)
    quiet = tb.aa_compare(aa_raw([0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, -0.1]), CAL)
    assert (
        quiet["update_recommended"] is True and "outside" in quiet["reasons"][0]
    )  # the calibration is too wide, too
    biased = tb.aa_compare(
        aa_raw([2.0, 2.2, 1.9, 2.1, 2.0, 2.2, 1.9, 2.1]), CAL
    )  # one arm always faster: not an A/A noise
    assert biased["bias_ci_excludes_zero"] == sorted(POINTS)
    assert [fp["state"] for fp in biased["false_positives_under_committed"]] == ["GAIN_CONFIRMED"] * 3
    assert biased["update_recommended"] is True


def test_engines_that_served_what_is_registered_are_served_and_table_a_lists_each_call_once(checkout):
    log = engine_log(ALL)
    served = served_of(checkout, log)
    assert served["state"] == "SERVED" and served["startup_guard"]["pass"] is True
    assert (served["qualified"], served["served_by_some_scheduler"], served["served_by_every_scheduler"]) == (
        4,
        4,
        4,
    )
    table = tb.table_a(log)
    assert table["schedulers"] == 4
    gemm = next(c for c in table["contracts"] if c["contract"] == "gemm@1.0")
    assert (gemm["served_points"], gemm["fallback_points"], gemm["kernels"], gemm["reasons"]) == (
        4,
        1,
        [kernel_ref()],
        ["no_workload"],
    )
    assert len(table["ops"]) == 6 and all(
        row["schedulers"] == 4 for row in table["ops"]
    )  # deduplicated across the engines
    assert table["routes"] == [{"target": "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
                                "route": "aklr.plugins.sglang.models.qwen3_5.api._gdn_forward", "result": "fallback",
                                "reason": "no_workload", "schedulers": 4}]  # fmt: skip


def test_engines_that_served_nothing_registered_make_the_run_invalid_and_block_its_gain_card(checkout):
    served = served_of(checkout, engine_log({}))
    assert served["state"] == "NO_TARGET_SERVED" and served["served_by_some_scheduler"] == 0
    assert (
        served["startup_guard"]["pass"] is True
    )  # the hooks were confirmed: it is the operators that are missing
    stages = {"sweep": {"state": tb.PASS}, "e2e": {"state": tb.PASS}}
    verdict, reasons = tb.decide(stages, served, ["sweep", "e2e", "evidence"])
    assert verdict == tb.INVALID_NO_TARGET and "served none of the 4 registered operators" in reasons[0]
    # it is invalid before it is anything else: a regression measured on an arm that ran no AKLR kernel is not one
    assert (
        tb.decide(
            {"sweep": {"state": tb.FAIL, "why": "REGRESSION"}, "e2e": {"state": tb.PASS}},
            served,
            ["sweep", "e2e"],
        )[0]
        == tb.INVALID_NO_TARGET
    )
    prints = tb.fingerprint(stages, served, tb.table_a(engine_log({})))
    assert prints["failed_legs"] == ["e2e"] and prints["expected_ops_errors"] and prints["served"] == []


def test_operators_served_by_some_engines_only_are_partial_and_still_published(checkout):
    served = served_of(checkout, engine_log({501: (1, 2, 4, 8), 502: (1, 2, 4, 8), 503: (1, 2), 504: ()}))
    assert served["state"] == "PARTIAL"
    assert (served["served_by_some_scheduler"], served["served_by_every_scheduler"]) == (4, 0)
    assert tb.decide({"sweep": {"state": tb.PASS}, "e2e": {"state": tb.PASS}}, served, ["sweep", "e2e"]) == (
        tb.PASS,
        [],
    )


def test_a_gain_card_needs_the_timed_arms_own_evidence(checkout):
    """Three ways another run's trace could stand in for the timed arm's, and does not."""
    ok = {"sweep": {"state": tb.PASS}, "e2e": {"state": tb.PASS}}
    # the timed arm served nothing, the evidence run served everything: invalid, whatever the evidence run shows
    timed, evidence = served_of(checkout, engine_log({})), served_of(checkout, engine_log(ALL))
    assert (timed["state"], evidence["state"]) == ("NO_TARGET_SERVED", "SERVED")
    verdict, _ = tb.decide(ok, timed, ["sweep", "e2e", "evidence"])
    assert verdict == tb.INVALID_NO_TARGET and tb.gain_card(verdict, timed, ok, True) == (
        False,
        tb.INVALID_NO_TARGET,
    )
    # the timed arm is not traced at op level (a pair run again after a resume, the evidence taken over from another
    # job): not judged, and no gain card
    untraced = served_of(checkout, engine_log(ALL), ops_log=None)
    verdict, _ = tb.decide(ok, untraced, ["sweep", "e2e", "evidence"])
    assert verdict == tb.INCOMPLETE and tb.gain_card(verdict, untraced, ok, True)[0] is False
    # no evidence run at all, the timed arm traced: judged on the timed arm, and a gain card
    traced = served_of(checkout, engine_log(ALL))
    verdict, _ = tb.decide(ok, traced, ["sweep", "e2e"])
    assert verdict == tb.PASS and tb.gain_card(verdict, traced, ok, True) == (True, None)
    # and never from a re-test, or a run without its pair
    assert (
        tb.gain_card(tb.PASS, traced, ok, False)[0] is False
        and tb.gain_card(tb.PASS, traced, {"sweep": {}}, True)[0] is False
    )
    assert tb.gain_card(tb.PASS, None, ok, True)[0] is False


def test_without_an_op_level_trace_or_a_registration_the_operators_are_not_judged_and_the_run_fails(checkout):
    log = engine_log(ALL)
    unjudged = served_of(checkout, log, ops_log=None)
    assert unjudged["state"] == "NOT_JUDGED" and unjudged["startup_guard"]["pass"] is True
    verdict, reasons = tb.decide({"e2e": {"state": tb.PASS}}, unjudged, ["e2e"])
    assert verdict == tb.INCOMPLETE and "NOT_JUDGED" in reasons[0]  # nothing failed, and nothing is shown
    assert tb.gain_card(verdict, unjudged, {"e2e": {}}, True) == (
        False,
        "NOT_JUDGED: the timed AKLR-on arm carries no op-level trace of its own",
    )
    assert (
        served_of(checkout, log, registered=None)["state"] == "NOT_JUDGED"
    )  # a mode the recipe says nothing of
    assert (
        served_of(checkout, log, mode="image", registered=[])["state"] == "UNREGISTERED_SERVED"
    )  # served, and held to nothing
    nothing = served_of(checkout, engine_log({}, provider=False), mode="image", registered=[])
    assert nothing["state"] == "NOTHING_REGISTERED"
    assert tb.decide({"e2e": {"state": tb.PASS}}, nothing, ["e2e"]) == (tb.PASS, [])


def test_engines_whose_hooks_or_provider_were_not_confirmed_fail_the_startup_guard(checkout):
    silent = served_of(checkout, engine_log(ALL, provider=False))
    assert silent["startup_guard"]["pass"] is False and any(
        "AITER PROVIDER" in e for e in silent["startup_guard"]["errors"]
    )
    verdict, reasons = tb.decide({"e2e": {"state": tb.PASS}}, silent, ["e2e"])
    assert verdict == tb.FAIL and any(
        r.startswith("engine guard (startup, weight epochs, routing replay): ") for r in reasons
    )
    prints = tb.fingerprint({"e2e": {"state": tb.PASS}}, silent, None)
    assert prints["provider_errors"] and not prints["hook_errors"]


# ------------------------------------------------------------------ the verdict and the ticket


def test_the_verdict_is_the_first_of_invalid_fail_incomplete_that_applies():
    ok = {
        "state": "SERVED",
        "startup_guard": {"pass": True, "errors": []},
        "expected_ops": {"problems": []},
        "qualified": 4,
    }
    passed, failed, short = (
        {"state": tb.PASS},
        {"state": tb.FAIL, "why": "REGRESSION at ['decode_bs8']"},
        {"state": tb.INCOMPLETE, "why": "G3 INSUFFICIENT_STEADY_STEPS"},
    )
    daily = ["sweep", "e2e", "evidence"]
    assert tb.decide({"sweep": passed, "e2e": passed, "evidence": {"state": "NOT_CAPTURED"}}, ok, daily) == (
        tb.PASS,
        [],
    )  # the evidence run gates nothing
    assert tb.decide({"sweep": failed, "e2e": passed}, ok, daily) == (
        tb.FAIL,
        ["sweep: REGRESSION at ['decode_bs8']"],
    )
    assert tb.decide({"sweep": passed, "e2e": short}, ok, daily)[0] == tb.INCOMPLETE
    assert tb.decide({"sweep": failed, "e2e": short}, ok, daily)[0] == tb.FAIL
    assert tb.decide({"sweep": passed}, ok, daily) == (tb.INCOMPLETE, ["e2e: did not run"])
    assert tb.decide({"e2e": passed}, ok, ["e2e"]) == (
        tb.PASS,
        [],
    )  # a stage that was not asked for is not missing
    assert tb.e2e_stage({"g3": None})["state"] == tb.FAIL
    assert tb.e2e_stage({"g3": {"state": "NEEDS_TOPUP"}})["state"] == tb.INCOMPLETE
    assert (
        tb.e2e_stage({"g3": {"state": "FAIL", "failed_checks": ["7_rollout_peak_hbm"]}})["why"]
        == "G3 FAIL: ['7_rollout_peak_hbm']"
    )


def test_an_arm_a_signal_ended_is_a_cut_pair_only_with_evidence_that_the_job_was_ended_from_outside():
    g3 = {
        "state": "FAIL",
        "failed_checks": ["1_both_runs_finished"],
        "checks": {"1_both_runs_finished": {"steps_parsed": {"off": 12, "on": 11}}},
    }
    preempted = {"source": "the scheduler's record: PREEMPTED 00:56:10"}
    cut = tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 0}, "on": {"rc": -15}}}, preempted)
    assert (
        cut["state"] == tb.INCOMPLETE and cut["cut_short"] == {"on": 15} and cut["termination"] == preempted
    )
    assert (
        "the AKLR-on arm was killed by signal 15 with 11 steps logged (the scheduler's record: PREEMPTED"
        in cut["why"]
    )
    assert tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 143}, "on": {"rc": 137}}}, preempted)[
        "cut_short"
    ] == {"off": 15, "on": 9}
    # the same signal with no record that the job was ended from outside: the run's own failure
    alone = tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 0}, "on": {"rc": -15}}})
    assert (
        alone["state"] == tb.FAIL
        and alone["killed"] == {"on": 15}
        and "no record that the job was preempted or cancelled" in alone["why"]
    )
    assert (
        tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 0}, "on": {"rc": -9}}})["state"] == tb.FAIL
    )  # the OOM killer sends one too
    # a crash is a crash, whatever the scheduler did to the job afterwards
    for crash in (-11, -6, 139, 134, -7):
        stage = tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 0}, "on": {"rc": crash}}}, preempted)
        assert stage["state"] == tb.FAIL and "not a signal a cancellation sends" in stage["why"], crash
    mixed = tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": -15}, "on": {"rc": -11}}}, preempted)
    assert mixed["state"] == tb.FAIL
    # an arm that ended non-zero of itself is a failure, as before
    assert (
        tb.e2e_stage({"g3": g3, "arms": {"off": {"rc": 0}, "on": {"rc": 1}}}, preempted)["state"] == tb.FAIL
    )
    ok = {
        "state": "SERVED",
        "startup_guard": {"pass": True, "errors": []},
        "expected_ops": {"problems": []},
        "qualified": 4,
    }
    verdict, reasons = tb.decide({"sweep": {"state": tb.PASS}, "e2e": cut}, ok, ["sweep", "e2e"])
    assert verdict == tb.INCOMPLETE and "cut short" in reasons[0]


def test_a_failed_run_names_what_failed_in_the_terms_triage_ranks_by(checkout):
    g3 = {"state": "FAIL", "failed_checks": ["4_convergence_risk_screen", "6_e2e_no_regression"], "checks": {
        "4_convergence_risk_screen": {"failed": ["train_rollout_kl"], "metrics": {"train_rollout_kl": {"off": 0.00024, "on": 0.0004, "limits": {"on_max": 0.0003}}}},
        "6_e2e_no_regression": {"off": 1350.0, "on": 1290.0, "delta_pct": -4.4, "limits": {"delta_pct_min": -3.0}}}}  # fmt: skip
    stages = {"sweep": {"state": tb.FAIL, "why": "REGRESSION", "board": {"alerts": [{"point": "decode_bs8", "delta_pct": -4.0,
                                                                                     "ci_hi_pct": -1.0, "mde_pct": 2.2}], "problems": []}},
              "e2e": {"state": tb.FAIL, "g3": g3}}  # fmt: skip
    log = engine_log(ALL)
    prints = tb.fingerprint(stages, served_of(checkout, log), tb.table_a(log))
    assert prints["failed_legs"] == ["e2e", "sweep"] and prints["failed_checks"] == [
        "e2e:4_convergence_risk_screen",
        "e2e:6_e2e_no_regression",
    ]
    assert [m["metric"] for m in prints["metrics_out_of_line"]] == [
        "rollout tok/s at decode_bs8",
        "train_rollout_kl",
        "E2E tok/GPU/s",
    ]
    assert (
        prints["served"]
        == [{"contract": "gemm@1.0", "kernel_refs": [kernel_ref()]}]
        == prints["served_by_failed_legs"]
    )
    summary = {"track": "B", "model_id": "qwen35-35b-a3b", "aiter_mode": "stack", "gpu_layout": "8", "fingerprint": prints,
               "legs": {name: {"state": stage["state"], "kind": name, "model": "Qwen3.5-35B-A3B"} for name, stage in stages.items()}}  # fmt: skip
    failure = triage.failure_of(summary)
    assert (
        failure["kinds"] == ["operator"]
        and failure["named_contracts"] == ["gemm@1.0"]
        and failure["named_kernels"] == [kernel_ref()]
    )
    who = {"author": "someone", "email": "someone@example.com", "date": "2026-12-19"}
    commits = [{"sha": "a" * 40, "pr": 801, "subject": "feat(gemm): a faster kernel (#801)", **who,
                "paths": ["aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k4096/x.json"]},
               {"sha": "b" * 40, "pr": 802, "subject": "docs: a README (#802)", "paths": ["README.md"], **who}]  # fmt: skip
    result = triage.triage(summary, commits, git=None, last_green="0" * 40, failed=SHA)
    assert result["suspects"][0]["sha"] == "a" * 40 and "README" not in json.dumps(result["suspects"])
    ticket = result["ticket_md"]
    assert (
        "benchmarks/rl_e2e/run_track_b.py run --model-id qwen35-35b-a3b --stages sweep,e2e,evidence --no-publish"
        in ticket
    )
    assert "--measured-dir" in ticket and "no command-line entry" not in ticket


# ------------------------------------------------------------------ utilization, the eval hook, the Kineto window


def test_the_jobs_utilization_is_the_mean_of_the_loggers_minutes_whole_and_by_stage(tmp_path):
    log = tmp_path / "gpu_util.log"
    log.write_text("\n".join(["1000 0.0 0 0 0 0 0 0 0 0", "1060 40.0 40 40 40 40 40 40 40 40", "1120 60.0 60 60 60 60 60 60 60 60",
                              "1180 80.0 100 100 100 100 60 60 60 60", "mean GPU use 45.0% over 4 min", ""]))  # fmt: skip
    util = tb.gpu_util(str(log), {"sweep": (1050, 1070), "e2e": (1100, 1130)})
    assert (util["status"], util["minutes"], util["cards"], util["mean_pct_so_far"]) == (
        "MEASURED",
        4,
        8,
        45.0,
    )
    assert util["by_stage"] == {
        "sweep": {"mean_pct": 50.0, "minutes": 2},
        "e2e": {"mean_pct": 70.0, "minutes": 2},
    }
    assert util["logger_final_line"] == "mean GPU use 45.0% over 4 min"
    assert report.final_gpu_util(log, {"windows": {}})["job_mean_pct"] == 45.0
    assert (
        tb.gpu_util(None, {})["status"] == "NOT_PROVIDED"
        and tb.gpu_util(str(tmp_path / "none"), {})["status"] == "UNREADABLE"
    )


def test_the_eval_hook_writes_every_samples_score_and_lets_miles_log_as_it_would(tmp_path, monkeypatch):
    from rl_e2e.runners import eval_scores_hook

    path = tmp_path / "scores" / "eval.jsonl"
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
    assert eval_scores_hook.log_eval_scores(24, args, data, {}) is False  # Miles's own logging goes on
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["rollout_id"], r["dataset"], r["index"], r["problem"], r["reward"], r["truncated"]) for r in rows] == [
        (24, "aime2024", 0, 0, 1, False), (24, "aime2024", 1, 0, 0, True), (24, "aime2024", 2, 1, None, False), (24, "aime2024", 3, 1, 1, False)]  # fmt: skip
    monkeypatch.delenv("RL_EVAL_SCORES_FILE")
    assert (
        eval_scores_hook.log_eval_scores(25, args, data, {}) is False
        and len(path.read_text().splitlines()) == 4
    )
    monkeypatch.setenv("RL_EVAL_SCORES_FILE", str(tmp_path / "scores"))  # a directory: it cannot be written
    assert (
        eval_scores_hook.log_eval_scores(26, args, data, {}) is False
    )  # reported, never raised into the run
    summary = tb.eval_summary(path)
    assert summary == {"24": {"aime2024": {"n": 4, "correct": 2, "no_reward": 1, "accuracy": 0.5}}}


def test_the_runners_quoted_python_block_holds_no_apostrophe():
    """The Ray runtime environment is built by `python3 -c '...'` inside runners/run_miles_grpo.sh: an apostrophe in
    it, even in a comment, ends the string and breaks the script (bash -n does not see it)."""
    text = (ROOT / "runners" / "run_miles_grpo.sh").read_text()
    block = text.split("python3 -c '\nimport json, os\n", 1)[1].split(
        'print(json.dumps({"env_vars": env}))\n\')', 1
    )[0]
    assert "'" not in block
    assert "RUNTIME_ENV_EXTRA" in block
    assert subprocess.run(["bash", "-n", str(ROOT / "runners" / "run_miles_grpo.sh")]).returncode == 0


def test_the_kineto_window_reads_the_engines_and_the_steps_from_the_run_log():
    from rl_e2e.runners import kineto_window

    log = ("(CommandActor pid=1) python3 -m sglang.launch_server --model-path /m --host 10.0.0.1 --port 20000\n"
           "(CommandActor pid=2) python3 -m sglang.launch_server --port 20001 --host 10.0.0.1 --tp-size 1\n"
           "(MegatronTrainRayActor pid=9) [2026-12-20 10:00:00.000 actor] perf.py:64 - perf 0: {'perf/step_time': 240.0}\n"
           "(MegatronTrainRayActor pid=9) [2026-12-20 10:01:30.000 actor] perf.py:64 - perf 1: {'perf/step_time': 90.0}\n"
           "(RolloutExecutor pid=7) [2026-12-20 10:01:31.000 rollout_executor] metrics.py:120 - perf 2: {'perf/rollout_time': 30.0}\n")  # fmt: skip
    assert kineto_window.engines_of(log) == [("10.0.0.1", 20000), ("10.0.0.1", 20001)]
    assert kineto_window.steps_ended(log) == [
        0,
        1,
    ]  # a step has ended when the trainer logged it, not the rollout side


@pytest.fixture(scope="module")
def drill(tmp_path_factory):
    """One whole run on the stand-ins, in the order of the drill: the evidence run, the A/A run on eight cards,
    the sweep on eight cards, the pair."""
    tmp_path = tmp_path_factory.mktemp("drill")
    path = tmp_path / "aklr_checkout" / GEMM_SCHEMA
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "contract_id": "gemm@1.0", "name": "gemm_n2048_k4096", "kernel": GEMM_KERNEL,
        "axes": {"m": {"type": "var"}, "n": {"type": "const", "value": 2048}, "k": {"type": "const", "value": 4096}},
        "workloads": [{"axes": {"m": m}, "accuracy": "passed", "speedup": 1.5} for m in (1, 2, 4, 8)],
    }))  # fmt: skip
    (tmp_path / "aklr_checkout" / "aklr" / "__init__.py").write_text("")
    # planned first, as a scheduled run is: the run is made from its plan and published under the plan's key
    assert planner.main(["--commit", SHA, "--gpu-runner", "aklr-gpu", "--image-digest", DIGEST, "--aiter-mode", "stack",
                         "--aiter-sha", "1bba3f6f", "--out", str(tmp_path / "plan")]) == 0  # fmt: skip
    plan = tmp_path / "plan" / "qwen35-35b-a3b" / "mi355x-8gpu" / "track_b" / "plan.json"
    rc, summary, out = run_track_b(tmp_path, str(tmp_path / "aklr_checkout"), stages="evidence,aa,sweep,e2e", on_log=engine_log(ALL),
                                   plan=str(plan))  # fmt: skip
    return SimpleNamespace(
        rc=rc,
        summary=summary,
        out=out,
        tmp_path=tmp_path,
        checkout=str(tmp_path / "aklr_checkout"),
        plan=plan,
    )


def test_the_whole_run_passes_on_the_stand_ins_stage_by_stage(drill):
    summary = drill.summary
    assert (drill.rc, summary["verdict"], summary["pass"]) == (0, tb.PASS, True), summary["reasons"]
    assert summary["stages_wanted"] == ["evidence", "aa", "sweep", "e2e"]  # run in the order asked for
    assert (
        summary["windows"]["evidence"][0]
        <= summary["windows"]["aa"][0]
        <= summary["windows"]["sweep"][0]
        <= summary["windows"]["e2e"][0]
    )
    assert {name: stage["state"] for name, stage in summary["stages"].items()} == dict.fromkeys(
        ("evidence", "aa", "sweep", "e2e"), tb.PASS
    )
    plan = json.loads(drill.plan.read_text())
    assert (
        summary["publishable"] is True
        and summary["gain_card_blocked"] is False
        and summary["run_key"] == plan["run_key"]
    )
    assert (
        summary["run_key_parts"] == plan["run_key_parts"] and summary["seed"] == plan["run_key_parts"]["seed"]
    )
    for kind in ("aa", "sweep"):
        raw = json.loads(Path(summary["stages"][kind]["raw"]).read_text())
        assert [r["gpu"] for r in raw["rounds"]] == list(range(8)) and len(raw["segments"]) == 1
        assert all(launch["ok"] for r in raw["rounds"] for launch in r["launches"])
        assert (
            sum(r["order"][0] == raw["arm_order"][0] for r in raw["rounds"]) == 4
        )  # the order alternates over the cards
    sweep = summary["stages"]["sweep"]
    assert (
        sweep["board"]["state"] == "INCONCLUSIVE" and sweep["board"]["rounds"] == 8 and not summary["alerts"]
    )
    on_env = Path(sweep["raw"]).parent.joinpath("sweep_logs_gpu3").glob("*_on.server.log")
    assert (
        '"SGLANG_PLUGINS": "sgl_amd_mono,aklr"' in next(on_env).read_text()
    )  # the image's plugins in both arms
    assert summary["stages"]["aa"]["sigma"]["decode_bs4"]["new_sigma_pct"] < 4.0


def test_the_pair_is_judged_by_g3_on_the_level_held_and_with_the_daily_sweep_as_its_ruler(drill):
    e2e = drill.summary["stages"]["e2e"]
    g3 = e2e["g3"]
    assert (
        g3["state"] == "PASS"
        and g3["thresholds"]["hbm_stat"] == "p95"
        and g3["thresholds"]["topup_done"] is True
    )
    assert (g3["thresholds"]["fixed_length"], g3["thresholds"]["max_steps"]) == (
        True,
        12,
    )  # run once at its length: no top-up
    hbm = g3["checks"]["7_rollout_peak_hbm"]
    # the G3 pair of 2026-12-16: the peak of the AKLR-on arm is 8 GiB above the off arm's, the level held 0.7 GiB
    assert hbm["stat"] == "p95" and hbm["pass"] is True and hbm["on_minus_off_gib"] < 4.0
    assert hbm["peak_gib"]["on"] - hbm["peak_gib"]["off"] > 4.0
    assert g3["checks"]["8_rollout_net_gain"]["ruler_a"]["state"] == "INCONCLUSIVE"
    assert e2e["run_ids"] == {
        "off": "20261220_track_b_async_4p4_aklr_off",
        "on": "20261220_track_b_async_4p4_aklr_on",
    }
    env = {
        arm: json.loads((drill.out / f"stub_env_track_b_aklr_{arm}.json").read_text())
        for arm in ("off", "on")
    }
    assert (env["off"]["AKLR_ENABLE"], env["on"]["AKLR_ENABLE"], env["on"]["AKLR_TRACE"]) == ("0", "1", "op")
    for arm in (
        "off",
        "on",
    ):  # each arm's window is its own: the runner's, never another arm's or the whole job's
        assert (
            e2e["arms"][arm]["window"]["source"] == "runner"
            and e2e["arms"][arm]["window"]["run_name"] == f"track_b_aklr_{arm}"
        )
    assert env["on"]["AKLR_AITER_PLUGIN"] == "1" and env["on"]["SEED"] == env["off"]["SEED"] == "1234"
    assert env["on"]["NUM_ROLLOUT"] == env["off"]["NUM_ROLLOUT"] == "12"


def test_the_evidence_run_is_traced_in_full_and_gives_both_tables(drill):
    summary = drill.summary
    env = json.loads((drill.out / "stub_env_track_b_aklr_on_evidence.json").read_text())
    assert (env["AKLR_TRACE"], env["NUM_ROLLOUT"], env["AKLR_ENABLE"]) == ("all", "5", "1")
    served = summary["served"]
    # the timed arm is judged on its own op-level trace; the evidence run's engines are reported beside
    assert (
        served["state"] == "SERVED"
        and served["operators_judged_on"] == "track_b_aklr_on" == served["guard_judged_on"]
    )
    assert (
        summary["evidence_served"]["state"] == "SERVED"
        and summary["evidence_served"]["run"] == "track_b_aklr_on_evidence"
    )
    assert summary["publishable"] is True and summary["gain_card_blocked_because"] is None
    a, b = summary["table_a"], summary["table_b"]
    assert a["from"] == "track_b_aklr_on_evidence" and a["schedulers"] == 4
    assert [c["contract"] for c in a["contracts"]] == ["gdn_decode@1.0", "gemm@1.0"]
    # opened in the first step after step 2 whose trainer waited for its batch: a steady step, as G3 classes it
    assert b["status"] == "CAPTURED" and b["window_in_step"] >= 3 and b["gpu_kernel_events"] == 30
    assert (b["steady"], b["sample"], b["window_step_class"]) == (True, "steady_state", "rollout_bound")
    assert b["step_classes"]["1"] == b["step_classes"]["2"] == "cold_start_backlog"
    assert summary["stages"]["evidence"]["state"] == tb.PASS
    assert [k["symbol"] for k in b["kernels"]][0].startswith("Cijk_") and b["kernels"][0]["calls"] == 10
    assert sum(k["share_pct"] for k in b["kernels"]) == pytest.approx(100.0, abs=0.1)
    assert "fused_moe_bf16_kernel" not in json.dumps(
        a
    )  # what the GPU ran is table B's, what was decided table A's


def test_a_run_whose_engines_served_nothing_registered_is_invalid_and_writes_its_ticket(tmp_path, checkout):
    rc, summary, out = run_track_b(tmp_path, checkout, stages="e2e,evidence", on_log=engine_log({}))
    assert (rc, summary["verdict"]) == (5, tb.INVALID_NO_TARGET)
    assert summary["publishable"] is False and summary["gain_card_blocked"] is True
    assert (
        summary["stages"]["e2e"]["state"] == tb.PASS
    )  # the pair itself held: it is what it was a pair of that did not
    ticket = (out / "triage_ticket.md").read_text()
    assert "Track B" in ticket and "run_track_b.py run" in ticket
    # published: nothing of it is a gain card
    results = tmp_path / "results"
    assert (
        report.main(
            ["track-b", "--run-dir", str(out), "--results", str(results), "--docs", str(tmp_path / "docs")]
        )
        == 0
    )
    assert not (results / "rl_e2e" / "daily").exists() and not (results / "rl_e2e" / "latest.json").exists()
    kept = json.loads((results / "rl_e2e" / "no_gain_card" / f"{summary['run_id']}.json").read_text())
    assert kept["gain_card_blocked_because"] == tb.INVALID_NO_TARGET
    manifest = json.loads((results / "manifest.json").read_text())
    assert (
        manifest["track_b"]["runs"] == []
        and manifest["track_b"]["history"] == []
        and manifest["track_b"]["latest"] is None
    )
    assert [(e["verdict"], e["blocked_because"]) for e in manifest["track_b"]["invalid"]] == [
        (tb.INVALID_NO_TARGET, tb.INVALID_NO_TARGET)
    ]
    assert report.validate(manifest, json.loads(report.SCHEMA_FILE.read_text())) == []


def test_a_retest_of_one_commit_is_never_published(tmp_path, checkout):
    rc, summary, out = run_track_b(
        tmp_path, checkout, stages="e2e,evidence", on_log=engine_log(ALL), extra=("--no-publish",)
    )
    assert (rc, summary["verdict"], summary["publish"], summary["publishable"]) == (0, tb.PASS, False, False)
    results = tmp_path / "results"
    assert (
        report.main(
            ["track-b", "--run-dir", str(out), "--results", str(results), "--docs", str(tmp_path / "docs")]
        )
        == 0
    )
    assert not (results / "rl_e2e").exists() and not (results / "gates").exists()


def test_a_measured_dir_is_handed_to_the_aklr_on_arms_as_aklrs_own_and_named_in_the_summary(
    tmp_path, checkout
):
    measured = tmp_path / "validation-report" / "schemas"
    measured.mkdir(parents=True)
    rc, summary, out = run_track_b(tmp_path, checkout, stages="e2e,evidence", on_log=engine_log(ALL),
                                   extra=("--measured-dir", str(measured), "--no-publish"))  # fmt: skip
    assert summary["schemas"] == "AKLR_MEASURED_DIR" and summary["measured_dir"] == str(measured)
    env = {arm: json.loads((out / f"stub_env_track_b_aklr_{arm}.json").read_text()) for arm in ("off", "on")}
    assert env["on"]["AKLR_MEASURED_DIR"] == str(measured) and env["off"]["AKLR_MEASURED_DIR"] is None
    assert "overlay" not in json.dumps(summary).lower()


# ------------------------------------------------------------------ what is published, and the manifest


@pytest.fixture(scope="module")
def published(drill):
    results, docs = drill.tmp_path / "results", drill.tmp_path / "docs"
    (results / "runs").mkdir(parents=True)
    for name in ("20261216_g3_async_4p4_aklr_off.json", "20261216_g3_async_4p4_aklr_on.json"):
        (results / "runs" / name).write_text((FIXTURE / name).read_text())
    (results / "gates").mkdir()
    # a summary of legs, as the publisher lists them for the manifest's track_a.history and the dashboard's lights
    # (made up: one leg green, one red on a check and not gating)
    legs = {"g1": {"kind": "g1", "model": "Qwen3.5-35B-A3B-4layer", "state": "PASS", "gpus": [0, 1], "wall_s": 612.0,
                   "steps": [{"kind": "g1", "state": "PASS", "result": {"checks": {"1_ran": True}}}]},
            "g2": {"kind": "g2", "model": "Qwen3.5-35B-A3B-4layer", "state": "FAIL", "gating": False, "gpus": [2], "wall_s": 498.5,
                   "steps": [{"kind": "g2", "state": "FAIL", "result": {"checks": {"2_same_rows_as_aklr_off": False}}}]}}  # fmt: skip
    (results / "gates" / "20261218_track_a_summary.json").write_text(json.dumps({
        "track": "A", "verdict": "PASS", "partial": True, "gpu_layout": "sliced", "aklr_sha": SHA, "aiter_mode": "stack",
        "node": "mi355x-node", "failed_legs": [], "legs": legs}))  # fmt: skip
    log = drill.out / "gpu_util_test.log"
    log.write_text(
        "1797410900 0.0 0 0 0 0 0 0 0 0\n1797411000 62.5 60 60 60 60 65 65 65 65\nmean GPU use 55.5% over 90 min\n"
    )
    plan = drill.plan
    assert report.main(["track-b", "--run-dir", str(drill.out), "--results", str(results), "--docs", str(docs),
                        "--plan", str(plan), "--job", "123"]) == 0  # fmt: skip
    return SimpleNamespace(results=results, docs=docs, manifest=json.loads((results / "manifest.json").read_text()),
                           run_id=drill.summary["run_id"], plan=json.loads(plan.read_text()))  # fmt: skip


def test_a_run_published_to_the_sites_section_is_a_section_the_site_builds(published, drill, tmp_path):
    """As the daily workflow publishes: .github/scripts/commit_site_data.sh gives the command rl/ of a checkout of
    site-data as its last argument, and .github/scripts/build_site.py then builds the site from that branch."""
    import importlib.util

    section = tmp_path / "site-data" / "rl"
    url = "https://github.com/AMD-AGI/AKLR/actions/runs/987654321"
    assert report.main(["track-b", "--run-dir", str(drill.out), "--plan", str(drill.plan), "--job", "987654321",
                        "--run-url", url, str(section)]) == 0  # fmt: skip
    # the section is the results' root, the page and its data
    latest = json.loads((section / "rl_e2e" / "latest.json").read_text())
    assert latest["groups"]["qwen35-35b-a3b/mi355x-8gpu/track_b"]["run_key"] == published.plan["run_key"]
    assert (section / "rl_e2e" / "daily" / f"{published.run_id}.json").is_file()
    assert (section / "data.js").read_text().startswith("// Written by rl_e2e/report.py")
    assert (section / "index.html").read_text() == (ROOT / "site" / "index.html").read_text()
    summary = json.loads((section / "section.json").read_text())
    assert (summary["id"], summary["path"], summary["targets"], summary["status_counts"]) == (
        "rl",
        "index.html",
        1,
        {"ok": 1},
    )
    assert summary["last_run"] == {"run_id": "987654321", "run_url": url, "commit": drill.summary["aklr_sha"]}
    # and what the planner skips on is read from there: the group is published under this run key
    assert (
        planner.published(section / "rl_e2e" / "latest.json")["qwen35-35b-a3b/mi355x-8gpu/track_b"][
            "complete"
        ]
        is True
    )
    spec = importlib.util.spec_from_file_location(
        "build_site", Path(__file__).resolve().parents[3] / ".github" / "scripts" / "build_site.py"
    )
    build_site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_site)
    assert (
        build_site.main(["--data", str(section.parent), "--out", str(tmp_path / "site"), "--commit", SHA])
        == 0
    )
    assert 'href="rl/index.html"' in (tmp_path / "site" / "index.html").read_text()
    text = "".join(p.read_text() for p in (tmp_path / "site" / "rl").rglob("*.json"))
    for private in ("/tmp/", "/shared_nfs", "/mnt/", "/root/"):
        assert private not in text, private


def test_the_manifest_holds_its_schema_and_the_dashboards_copy_is_the_same(published):
    manifest = published.manifest
    schema = json.loads(report.SCHEMA_FILE.read_text())
    assert manifest["schema_version"] == "1.1.0" and report.validate(manifest, schema) == []
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(schema)
    assert list(jsonschema.Draft202012Validator(schema).iter_errors(manifest)) == []
    script = (published.docs / "data.js").read_text()
    assert json.loads(script.split("window.RL_MANIFEST = ", 1)[1].rstrip().rstrip(";")) == manifest
    assert report.main(["validate", "--results", str(published.results)]) == 0


@pytest.mark.parametrize(("break_it", "said"), [
    (lambda m: m.update(schema_version="1.0.0"), "schema_version"),
    (lambda m: m["track_b"]["runs"][0].update(verdict="INVALID_NO_TARGET_SERVED"), "verdict"),
    (lambda m: m["track_b"]["runs"][0].update(gain_card_blocked=True), "gain_card_blocked"),
    (lambda m: m["track_b"]["runs"][0]["e2e"].update(regime="gpu_bound"), "none of the alternatives"),
    (lambda m: m["track_b"]["runs"][0]["sweep"]["points"][0].update(state="PASS"), "none of the alternatives"),
    (lambda m: m["track_b"]["runs"][0].pop("table_b"), "table_b"),
    (lambda m: m["convergence"]["verdicts"].append({"run_id": "x", "state": "WARN"}), "state"),
    (lambda m: m["convergence"]["states"].append("WARN"), "WARN"),
    (lambda m: m.pop("env_ledger"), "env_ledger"),
    (lambda m: m.update(pages_url="https://example.github.io"), "pages_url"),
])  # fmt: skip
def test_a_manifest_that_breaks_the_contract_is_told(published, break_it, said):
    manifest = json.loads(json.dumps(published.manifest))
    break_it(manifest)
    problems = report.validate(manifest, json.loads(report.SCHEMA_FILE.read_text()))
    assert problems and any(said in problem for problem in problems), problems


def test_the_published_run_carries_the_four_views_data_and_no_place_it_was_made_in(published):
    (entry,) = published.manifest["track_b"]["runs"]
    assert (
        entry["verdict"] == "PASS"
        and entry["env"]["run_key"] == published.plan["run_key"]
        and entry["env"]["aklr_sha"] == SHA
    )
    e2e = entry["e2e"]  # view 1
    assert e2e["regime"] == "rollout_bound" and set(e2e["arms"]["on"]["segments"]) == set(report.SEGMENTS)
    for arm in ("off", "on"):
        parts = e2e["arms"][arm]["segments"]
        assert sum(parts.values()) == pytest.approx(
            e2e["arms"][arm]["step_time_s"], abs=0.01
        )  # five parts make the step
    assert e2e["delta_pct"]["e2e_tok_per_gpu_s"] == pytest.approx(
        (e2e["arms"]["on"]["e2e_tok_per_gpu_s"] / e2e["arms"]["off"]["e2e_tok_per_gpu_s"] - 1) * 100, abs=0.01
    )
    assert e2e["rollout_active"]["status"] == "NOT_INSTRUMENTED"  # said, not left empty
    assert e2e["health"]["rollout_hbm"]["stat"] == "p95" and e2e["health"]["abs_diff"]["status"] == "PASS"
    sweep = entry["sweep"]  # view 2
    assert [p["name"] for p in sweep["points"]] == ["decode_bs4", "decode_bs1", "prefill_s"] and sweep[
        "rounds"
    ] == 8
    assert all(
        p["ci_lo_pct"] <= p["delta_pct"] <= p["ci_hi_pct"] and p["mde_pct"] > 0 and p["tok_s"]["off"] > 0
        for p in sweep["points"]
    )
    assert sweep["points"][0]["kind"] == "decode" and sweep["points"][2]["prompt_tokens"] == 2048
    assert entry["aa"]["points"][0]["new_sigma_pct"] is not None
    assert (
        entry["served"]["state"] == "SERVED"
        and entry["table_a"]["contracts"]
        and entry["table_b"]["status"] == "CAPTURED"
    )  # views 3, 4
    assert entry["gpu_util"]["job_mean_pct"] == 55.5
    text = json.dumps(published.manifest) + "".join(p.read_text() for p in published.results.rglob("*.json"))
    for private in ("/tmp/", "/shared_nfs", "/mnt/", "/root/"):
        assert private not in text, private


def test_latest_json_is_what_the_planner_skips_on_and_where_the_last_green_commit_is(published, tmp_path):
    latest = json.loads((published.results / "rl_e2e" / "latest.json").read_text())
    entry = latest["groups"]["qwen35-35b-a3b/mi355x-8gpu/track_b"]
    assert entry["complete"] is True and entry["verdict"] == "PASS" and entry["run_id"] == published.run_id
    assert entry["run_key_parts"] == published.plan["run_key_parts"]
    assert (
        latest["last_green"]["track_b"]["aklr_sha"] == SHA
        and latest["last_green"]["track_b"]["miles_image_digest"] == DIGEST
    )
    assert (
        entry["run_key"] == published.plan["run_key"]
    )  # the run's own plan's key: what a plan made now skips on
    (tmp_path / "latest.json").write_text(json.dumps(latest))
    again = make_plan(tmp_path, **{"--gpu-runner": "aklr-gpu"})
    assert group(again)["status"] == "skipped"
    moved = make_plan(tmp_path, **{"--gpu-runner": "aklr-gpu", "--commit": "1" * 40})
    assert group(moved)["status"] == "planned" and group(moved)["changed_parts"] == ["aklr_sha"]


def test_the_history_starts_with_the_earlier_gate_pairs_and_the_ledger_names_every_track(published):
    history = published.manifest["track_b"]["history"]
    assert [(p["source"], p["run_id"]) for p in history] == [
        ("g3_pair", "g3_mi355x-whitelist-e_20261216"),
        ("track_b", published.run_id),
    ]
    assert history[0]["e2e_tok_per_gpu_s"]["off"] > 0 and history[1]["regime"] == "rollout_bound"
    assert {row["track"] for row in published.manifest["env_ledger"]} == {"A", "B"}
    lights = published.manifest["track_a"]["history"]
    assert lights and all(
        {"name", "kind", "state", "gating"} <= set(leg) for run in lights for leg in run["legs"]
    )
    (run,) = lights
    assert (run["date"], run["verdict"], run["partial"]) == ("2026-12-18", "PASS", True)
    assert [(leg["name"], leg["state"], leg["gating"], leg["why"]) for leg in run["legs"]] == [
        ("g1", "PASS", True, None), ("g2", "FAIL", False, "g2: 2_same_rows_as_aklr_off")]  # fmt: skip


def test_a_red_run_is_published_red_and_does_not_move_the_last_green_commit(published, tmp_path):
    results = tmp_path / "results"
    summary = {"summary_version": 1, "track": "B", "run_id": "20261221_track_b_qwen35-35b-a3b", "model_id": "qwen35-35b-a3b",
               "target": "mi355x-8gpu", "verdict": "FAIL", "reasons": ["sweep: REGRESSION at ['decode_bs8']"], "publishable": True,
               "gain_card_blocked": False, "publish": True, "aklr_sha": "2" * 40, "image_digest": DIGEST, "run_key": "r" * 64,
               "aiter_mode": "stack", "started": "2026-12-21T02:00:00Z", "ended": "2026-12-21T03:20:00Z",
               "stages": {"sweep": {"state": "FAIL", "why": "REGRESSION at ['decode_bs8']"}, "e2e": {"state": "PASS"}}}  # fmt: skip
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "track_b_summary.json").write_text(json.dumps(summary))
    (results / "rl_e2e").mkdir(parents=True)
    (results / "rl_e2e" / "latest.json").write_text(
        (published.results / "rl_e2e" / "latest.json").read_text()
    )
    (results / "runs").mkdir()
    assert (
        report.main(
            [
                "track-b",
                "--run-dir",
                str(run_dir),
                "--results",
                str(results),
                "--docs",
                str(tmp_path / "docs"),
            ]
        )
        == 0
    )
    latest = json.loads((results / "rl_e2e" / "latest.json").read_text())
    entry = latest["groups"]["qwen35-35b-a3b/mi355x-8gpu/track_b"]
    assert (entry["verdict"], entry["complete"], entry["run_key"]) == ("FAIL", True, "r" * 64)
    assert (
        latest["last_green"]["track_b"]["aklr_sha"] == SHA
    )  # the range triage looks in starts at the last PASS
    manifest = json.loads((results / "manifest.json").read_text())
    assert (
        manifest["track_b"]["latest"] == summary["run_id"]
        and manifest["track_b"]["runs"][0]["verdict"] == "FAIL"
    )


def test_paths_and_addresses_are_taken_out_of_what_is_published():
    """What goes to a public site names no place it was made in: a run's own directories by name, then shared
    storage, a node's own disks and addresses by their shape."""
    summary = {
        "out_dir": "/tmp/tmp.Ab12/out",
        "local_dir": "/root/rl_local",
        "aklr_root": "/tmp/tmp.Ab12/src",
    }
    dirty = {"log": "/tmp/tmp.Ab12/out/sweep/sweep_raw.json", "local": "/root/rl_local/Qwen3.5-35B-A3B",
             "weights": "/shared_nfs/team/hub/models--Qwen--Qwen3.5-35B-A3B", "disk": "/mnt/nvme0/scratch/jit",
             "engine": "192.0.2.17:20000", "bench": [f"{ROOT}/recipes/rl_e2e.yaml"], "aklr": "/tmp/tmp.Ab12/src",
             "sha": SHA, "share_pct": 12.5}  # fmt: skip
    clean = report.sanitize(dirty, report.places_of(summary))
    assert clean == {"log": "<results>/sweep/sweep_raw.json", "local": "<node-local>/Qwen3.5-35B-A3B",
                     "weights": "<shared>", "disk": "<node-local>", "engine": "<ip>:20000",
                     "bench": ["<bench>/recipes/rl_e2e.yaml"], "aklr": "<aklr>", "sha": SHA, "share_pct": 12.5}  # fmt: skip


def test_the_dashboard_is_one_file_that_asks_the_network_for_nothing():
    """site/index.html opens from a file:// URL and from the Pages site alike: no fetch, no CDN, no storage, no
    module script, no form. Its data is the script beside it."""
    import re

    page = (ROOT / "site" / "index.html").read_text()
    for token in FORBIDDEN:
        assert token not in page, token
    sources = re.findall(r'<(?:script|link|img)\b[^>]*\b(?:src|href)="([^"]+)"', page)
    assert sources == ["data.js"], (
        sources
    )  # the manifest, as a script beside the page; nothing else is loaded
    assert "RL_MANIFEST" in page
    for needed in ("BASELINE_CALIBRATING", "NEEDS_RECHECK", "TARGET_NOT_REACHED", "NOT_INSTRUMENTED", "rollout_bound", "train_bound",
                   "INVALID_NO_TARGET_SERVED", "Table A", "Table B",
                   # the daily pair's mechanisms, its eval after the last step, its last steps, and a table B made on request
                   "Mechanisms of the pair", "Eval after the last step", "WITHIN_TOLERANCE", "Convergence of the pair",
                   "NOT_RUN", "low-frequency, on request"):  # fmt: skip
        assert needed in page, needed
    assert "<svg" in page and "<canvas" not in page  # the charts are inline SVG


# ------------------------------------------------------------------ the recipe


def test_the_recipe_names_one_enabled_model_a_reserved_second_seat_and_what_each_stage_needs():
    config = tb.load_config(CONFIG)
    assert config["schemas"] == "committed" and "overlay" not in CONFIG.read_text().replace("no overlay", "")
    enabled = [name for name, model in config["models"].items() if model.get("enabled")]
    assert (
        enabled == ["qwen35-35b-a3b"] and len(config["models"]) == 2
    )  # at most two models are measured whole
    with pytest.raises(tb.ConfigError, match="disabled"):
        tb.group_of(config, "qwen38-next")
    with pytest.raises(tb.ConfigError, match="not in the config"):
        tb.group_of(config, "glm5")
    model = tb.group_of(config, "qwen35-35b-a3b")
    assert model["topology"] == "fully_async_4p4" and model["seed"] == 1234
    track = model["track_b"]
    assert track["sweep"]["gpus"] in tb.SWEEP_GPUS and (ROOT / track["sweep"]["calibration"]).is_file()
    assert (track["e2e"]["steps"], track["e2e"]["hbm_stat"], track["e2e"]["max_rollout_hbm_delta_gib"]) == (
        25,
        "p95",
        4.0,
    )
    assert track["e2e"]["aklr_trace"] == "op"  # the timed arm shows what it served in its own log
    assert track["evidence"]["kineto"]["steady_rollout_s"] == 1.0 and track["evidence"]["steps"] >= 8
    assert model["data_order"] == {"rollout_shuffle": True, "rollout_seed": 42}
    assert set(track["expect_served"]) == {"stack", "image"} and track["expect_served"]["image"] == []
    long_run = model["convergence"]
    assert (long_run["steps"], long_run["eval"]["interval"], long_run["baselines_needed"]) == (50, 25, 3)
    assert long_run["baseline_seeds"][0] == 1234 and len(set(long_run["baseline_seeds"])) == 3
    manifest = json.loads((ROOT / long_run["eval"]["sets"]).read_text())
    assert [(s["name"], s["problems"]) for s in manifest["sets"]] == [("math500_100", 100), ("aime2024", 30)]
    assert len(set(manifest["sets"][0]["ids"])) == 100


def test_the_fixed_eval_is_held_to_its_manifest(tmp_path):
    from rl_e2e import eval_sets

    rows = [
        {"problem": f"What is {i} + {i}?", "answer": str(2 * i), "unique_id": f"test/algebra/{i}.json"}
        for i in range(500)
    ]
    math500 = tmp_path / "test.jsonl"
    math500.write_text("".join(json.dumps(r) + "\n" for r in rows))
    aime = tmp_path / "aime-2024.jsonl"
    aime.write_text(
        "".join(
            json.dumps({"prompt": [{"role": "user", "content": f"aime {i}"}], "label": str(i)}) + "\n"
            for i in range(30)
        )
    )
    manifest = eval_sets.select(math500, aime)
    assert manifest["problems"] == 130 and eval_sets.math500_ids(rows) == manifest["sets"][0]["ids"]
    assert (
        eval_sets.math500_ids(list(reversed(rows))) == manifest["sets"][0]["ids"]
    )  # by the ids alone, not by the file's order
    built = eval_sets.build(manifest, math500, aime, tmp_path / "sets")
    assert [b["problems"] for b in built] == [100, 30] and eval_sets.check(manifest, tmp_path / "sets") == []
    first = json.loads((tmp_path / "sets" / "math500_100.jsonl").read_text().splitlines()[0])
    assert (
        first["prompt"][0]["content"].startswith("Solve the following math problem step by step.")
        and "\\boxed" in first["prompt"][0]["content"]
    )
    with (tmp_path / "sets" / "math500_100.jsonl").open("a") as f:
        f.write(json.dumps({"prompt": [], "label": "x"}) + "\n")
    assert "101 problems" in eval_sets.check(manifest, tmp_path / "sets")[0]
    rows[0]["problem"] = "another problem"
    math500.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="not the MATH-500 file"):
        eval_sets.build(manifest, math500, aime, tmp_path / "sets2")


def test_the_recipes_registrations_read_against_the_aklr_checkout():
    from rl_e2e import smoke_verdict

    targets = smoke_verdict.expected_targets(AKLR_ROOT, REGISTERED)
    assert [t["workload_key"] for t in targets] == ["m=1", "m=2", "m=4", "m=8"]
    assert all(t["qualified"] and t["contract_id"] == "gemm@1.0" for t in targets)


def test_an_aklr_on_arm_loads_the_images_plugins_too_when_they_are_named(tmp_path, monkeypatch):
    from rl_e2e.gates import gate_common

    monkeypatch.delenv("SGLANG_PLUGINS_BASE", raising=False)
    # where nothing is named: the image's own plugin in both arms, so that the arms differ in AKLR alone
    assert gate_common.aklr_env(True, tmp_path)["SGLANG_PLUGINS"] == "sgl_amd_mono,aklr"
    assert gate_common.aklr_env(False, tmp_path)["SGLANG_PLUGINS"] == "sgl_amd_mono"
    monkeypatch.setenv("SGLANG_PLUGINS_BASE", "sgl_amd_mono")
    assert gate_common.aklr_env(True, tmp_path)["SGLANG_PLUGINS"] == "sgl_amd_mono,aklr"
    assert gate_common.aklr_env(False, tmp_path)["SGLANG_PLUGINS"] == "sgl_amd_mono"


# ------------------------------------------------------------------ a run that was cut short, made again


def test_a_cut_run_is_resumed_from_its_finished_stages_and_the_pair_is_run_again_whole(drill, tmp_path):
    """The drill's results stand for a preempted job's: its evidence, A/A and sweep stages are taken over with their
    files, the sweep is judged again against this call's calibration, and both arms of the pair run again."""
    cut = json.loads((drill.out / "track_b_summary.json").read_text())
    cut["stages"]["e2e"] = {
        "state": tb.FAIL,
        "why": "G3 FAIL: ['1_both_runs_finished']",
        "arms": {"off": {"rc": 0}, "on": {"rc": -15}},
    }
    previous = tmp_path / "run_cut"
    import shutil

    shutil.copytree(drill.out, previous)
    cut["out_dir"] = str(drill.out.resolve())  # as the cut job wrote it: the paths of its own results
    (previous / "track_b_summary.json").write_text(json.dumps(cut))
    for name in ("stub_env_track_b_aklr_on_evidence.json",):
        (previous / name).unlink()
    rc, summary, out = run_track_b(tmp_path, drill.checkout, stages="evidence,aa,sweep,e2e", on_log=engine_log(ALL),
                                   extra=("--resume-from", str(previous)))  # fmt: skip
    assert (rc, summary["verdict"]) == (0, tb.PASS), summary["reasons"]
    resumed = summary["resumed_from"]
    assert resumed["stages"] == ["evidence", "aa", "sweep"] and resumed["not_taken"] == {
        "e2e": "the pair is one job's: both arms are run again"
    }
    assert not (out / "stub_env_track_b_aklr_on_evidence.json").exists()  # the evidence run was not run again
    assert (out / "stub_env_track_b_aklr_off.json").exists() and (
        out / "stub_env_track_b_aklr_on.json"
    ).exists()
    sweep = summary["stages"]["sweep"]
    assert sweep["resumed"] is True and sweep["raw"].startswith(str(out)) and Path(sweep["raw"]).is_file()
    assert sweep["as_run"]["state"] == tb.PASS and Path(sweep["as_run"]["verdict_file"]).is_file()
    assert summary["stages"]["evidence"]["resumed"] is True and summary["table_b"]["status"] == "CAPTURED"
    # the pair that was run again is judged on its own timed arm; the evidence taken over is only reported beside
    assert (
        summary["served"]["state"] == "SERVED"
        and summary["served"]["operators_judged_on"] == "track_b_aklr_on"
    )
    assert summary["evidence_served"]["taken_over_from"] == cut["run_id"]
    assert (
        summary["stages"]["e2e"]["g3"]["checks"]["8_rollout_net_gain"]["ruler_a"]["state"] == "INCONCLUSIVE"
    )
    assert str(previous) not in json.dumps({k: v for k, v in summary.items() if k != "resumed_from"})
    # published whole, as one run: the copies are found under the run's own directory
    results = tmp_path / "results"
    assert (
        report.main(
            ["track-b", "--run-dir", str(out), "--results", str(results), "--docs", str(tmp_path / "docs")]
        )
        == 0
    )
    entry = json.loads((results / "rl_e2e" / "daily" / f"{summary['run_id']}.json").read_text())
    assert (
        entry["sweep"]["points"]
        and entry["aa"]["points"]
        and entry["resumed_from"]["stages"] == ["evidence", "aa", "sweep"]
    )


def test_a_run_of_another_commit_or_with_broken_rounds_is_not_taken_over():
    previous = {"aklr_sha": SHA, "image_digest": DIGEST, "aiter_mode": "stack", "aiter_sha": "1", "measured_dir": None,
                "model_id": "m", "seed": 1234, "stages": {
                    "aa": {"raw": "r", "rounds_measured": 8, "rounds_asked": 8, "exit_codes": {"0": 0}},
                    "sweep": {"raw": "r", "rounds_measured": 7, "rounds_asked": 8, "exit_codes": {"0": 0}},
                    "evidence": {"arm": {"rc": -15}}, "e2e": {"state": "PASS"}}}  # fmt: skip
    this = {
        k: previous[k]
        for k in ("aklr_sha", "image_digest", "aiter_mode", "aiter_sha", "measured_dir", "model_id", "seed")
    }
    taken = tb.resumable(previous, ["evidence", "aa", "sweep", "e2e"], this)
    assert (
        taken["aa"] == ""
        and "not whole" in taken["sweep"]
        and "did not end" in taken["evidence"]
        and "run again" in taken["e2e"]
    )
    assert tb.resumable(previous, ["aa", "side"], this)["side"] == "it did not run there"
    other = tb.resumable(previous, ["aa"], this | {"aklr_sha": "0" * 40})
    assert "another commit" in other["aa"]
    failed_card = {
        **previous,
        "stages": {
            "aa": {"raw": "r", "rounds_measured": 8, "rounds_asked": 8, "exit_codes": {"0": 0, "3": 1}}
        },
    }
    assert "not whole" in tb.resumable(failed_card, ["aa"], this)["aa"]


def test_a_long_run_is_published_with_its_verdict_and_its_group_is_what_a_weekly_plan_skips_on(tmp_path):
    record = {"run_id": "20261221_l4_long50_async_4p4_aklr_off_seed1234", "arm": "off", "seed": 1234, "steps_wanted": 50, "rc": 0,
              "model_id": "qwen35-35b-a3b", "model": "Qwen3.5-35B-A3B", "run_key": "w" * 64, "node": "mi355x-test", "wall_s": 5200.0,
              "ended": "2026-12-21T10:04:00Z", "window": {"start_epoch": 1000, "end_epoch": 6200},
              "out_dir": "/shared_nfs/x/aklr_rl_bench/rlci_daily_b/run_1", "eval": {"manifest": "fixed_eval_v1", "sha256": "e", "problems": 130, "interval": 25}}  # fmt: skip
    verdict = {"state": "BASELINE_CALIBRATING", "priority": "P2", "role": "baseline", "why": ["no golden baseline yet"],
               "baselines": {"label": "1/3", "band": "b"}, "eval": {"final_accuracy": 0.7, "points": []},
               "reward": {"tail_mean": 0.56, "by_step": [0.1, 0.2]}, "time_to_target": {"state": "REACHED", "step": 25}}  # fmt: skip
    (tmp_path / "record.json").write_text(json.dumps(record))
    (tmp_path / "verdict.json").write_text(json.dumps(verdict))
    log = tmp_path / "gpu_util.log"
    log.write_text(
        "1100 70.0 70 70 70 70 70 70 70 70\n1160 72.0 72 72 72 72 72 72 72 72\nmean GPU use 70.7% over 89 min\n"
    )
    results = tmp_path / "results"
    assert report.main(["convergence", "--verdict", str(tmp_path / "verdict.json"), "--record", str(tmp_path / "record.json"),
                        "--gpu-util-log", str(log), "--job", "7", "--results", str(results), "--docs", str(tmp_path / "docs")]) == 0  # fmt: skip
    manifest = json.loads((results / "manifest.json").read_text())
    (card,) = manifest["convergence"]["verdicts"]
    assert (card["state"], card["priority"], card["baselines_label"], card["gpu_util_pct"]) == (
        "BASELINE_CALIBRATING",
        "P2",
        "1/3",
        70.7,
    )
    assert card["time_to_target"]["state"] == "REACHED" and card["reward_by_step"] == [0.1, 0.2]
    assert [row["track"] for row in manifest["env_ledger"]] == ["L4"]
    latest = json.loads((results / "rl_e2e" / "latest.json").read_text())
    assert latest["groups"]["qwen35-35b-a3b/mi355x-8gpu/convergence/off"]["run_key"] == "w" * 64
    assert latest["groups"]["qwen35-35b-a3b/mi355x-8gpu/convergence/off"]["complete"] is True
    assert "/shared_nfs" not in (results / "convergence" / f"{record['run_id']}.json").read_text()


# ------------------------------------------------------------------ Agent Review round 1


def test_a_run_on_schemas_that_are_not_committed_is_never_published_even_without_no_publish(
    tmp_path, checkout
):
    """R1-8: --measured-dir alone (the flag --no-publish forgotten) is a re-test: the run says so, and the publisher
    refuses it on its own reading of the summary."""
    measured = tmp_path / "validation-report" / "schemas"
    measured.mkdir(parents=True)
    rc, summary, out = run_track_b(
        tmp_path,
        checkout,
        stages="e2e,evidence",
        on_log=engine_log(ALL),
        extra=("--measured-dir", str(measured)),
    )
    assert (summary["verdict"], summary["publish"], summary["retest"], summary["publishable"]) == (
        tb.PASS,
        False,
        True,
        False,
    )
    assert summary["gain_card_blocked_because"].startswith("a re-test of one commit")
    results = tmp_path / "results"
    assert (
        report.main(
            ["track-b", "--run-dir", str(out), "--results", str(results), "--docs", str(tmp_path / "docs")]
        )
        == 0
    )
    assert not (results / "rl_e2e").exists() and not (results / "gates").exists()
    assert json.loads((results / "manifest.json").read_text())["track_b"]["runs"] == []
    # a summary that claims to be publishable and names a measured dir is refused all the same
    forged = json.loads((out / "track_b_summary.json").read_text()) | {
        "publish": True,
        "publishable": True,
        "retest": False,
    }
    (out / "forged.json").write_text(json.dumps(forged))
    assert report.main(["track-b", "--run-dir", str(out), "--summary-name", "forged.json", "--results", str(results),
                        "--docs", str(tmp_path / "docs")]) == 0  # fmt: skip
    assert not (results / "rl_e2e").exists()


def test_a_plan_of_another_track_seed_or_commit_is_refused_and_the_plans_seed_is_the_runs(tmp_path):
    """R1-7: the plan a run is started from is held to the run."""
    own = dry_run(tmp_path, "--plan", str(plan_file(tmp_path, "p0")))
    assert own.returncode == 0 and json.loads(own.stdout)["meta"]["seed"] == 1234
    other_seed = dry_run(tmp_path, "--plan", str(plan_file(tmp_path, "p1", "--seed", "2345")))
    meta = json.loads(other_seed.stdout)["meta"]
    assert (meta["seed"], meta["run_key_parts"]["seed"]) == (
        2345,
        2345,
    )  # the plan's seed is what runs, under the plan's key
    wrong_track = dry_run(
        tmp_path, "--plan", str(plan_file(tmp_path, "p2", "--track", "convergence", "--seed", "2345"))
    )
    assert wrong_track.returncode == 64 and "track 'convergence'" in wrong_track.stderr
    for name, flags, said in (
        ("p3", ("--aiter-mode", "image"), "aiter_mode"),
        ("p4", ("--image-digest", "sha256:other"), "miles_image_digest"),
    ):
        refused = dry_run(tmp_path, "--plan", str(plan_file(tmp_path, name, *flags)))
        assert refused.returncode == 64 and said in refused.stderr, refused.stderr
    assert tb.bind_plan(None, track="track_b", model_id="m", said={}) == {}
    with pytest.raises(tb.ConfigError, match="AKLR-off arm, this run of AKLR-on"):
        tb.bind_plan(json.loads(plan_file(tmp_path, "p5", "--track", "convergence").read_text()), track="convergence",
                     model_id="qwen35-35b-a3b", arm="on", said={})  # fmt: skip


def test_a_run_is_published_under_its_own_plans_key_only(drill, tmp_path):
    other = plan_file(tmp_path, "other", "--seed", "2345")
    results = tmp_path / "results"
    assert report.main(["track-b", "--run-dir", str(drill.out), "--results", str(results), "--docs", str(tmp_path / "docs"),
                        "--plan", str(other)]) == 2  # fmt: skip
    assert not (results / "rl_e2e").exists()


def test_an_arm_without_its_window_gets_no_memory_samples_and_no_utilization(drill, tmp_path):
    """R1-6: a killed arm's runner writes no window. The arm is then not given the whole job's memory samples, and
    no utilization is made up for it; with its own window (from its log) it is sliced as any arm."""
    stub_config(tmp_path)
    run_dir = cut_run(drill, tmp_path)
    whole = sum(1 for _ in open(run_dir / "mem_monitor_test.csv")) - 1
    read = reread(run_dir, drill.checkout)
    on = json.loads(Path(read["stages"]["e2e"]["run_json"]["on"]).read_text())
    assert on["train_metrics"].get("hbm_samples") in (None, 0) and whole > 100
    hbm = read["stages"]["e2e"]["g3"]["checks"]["7_rollout_peak_hbm"]
    # the arm's memory is not known, and the check does not pass on another arm's samples
    assert hbm["p95_gib"]["on"] is None and hbm["p95_gib"]["off"] is not None and hbm["pass"] is False
    assert "e2e_on" not in read["windows"] and "e2e_off" in read["windows"]
    assert (
        read["stages"]["e2e"]["state"] == tb.FAIL
        and "no record that the job was preempted" in read["stages"]["e2e"]["why"]
    )
    given = reread(run_dir, drill.checkout, "--window", "on=1797412580,1797414207", "--window-source", "the arm's log",
                   "--scheduler-state", "PREEMPTED 00:56:10 node")  # fmt: skip
    on = json.loads(Path(given["stages"]["e2e"]["run_json"]["on"]).read_text())
    assert (
        0 < on["train_metrics"]["hbm_samples"] < whole
        and on["environment"]["window_source"] == "the arm's log"
    )
    assert given["windows"]["e2e_on"] == [1797412580, 1797414207]
    assert given["stages"]["e2e"]["state"] == tb.INCOMPLETE and given["verdict"] == tb.INCOMPLETE
    assert given["reread"]["as_run"]["verdict"] == tb.PASS and given["termination"]["source"].startswith(
        "the scheduler's record"
    )
    with pytest.raises(SystemExit):
        tb.main(
            ["reread", "--run-dir", str(run_dir), "--out", "x.json"]
        )  # the checkout is needed to judge what was served
    assert (
        tb.main(
            [
                "reread",
                "--run-dir",
                str(run_dir),
                "--out",
                "x.json",
                "--aklr-root",
                drill.checkout,
                "--scheduler-state",
                "FAILED 00:01:00",
            ]
        )
        == 64
    )  # a failure is not a cancellation


def test_a_profiler_window_is_a_steady_sample_only_in_a_step_g3_calls_steady(tmp_path):
    """R1-4: the window of 2026-12-20 opened in step 3 of a run whose steps 1-3 found their batch ready (a backlog):
    it is a cold-start diagnostic, not the steady-state table B."""
    from rl_e2e.runners import kineto_window

    log = tmp_path / "evidence.log"
    captured = {"status": "CAPTURED", "window_in_step": 3, "kernels": []}
    log.write_text(
        evidence_log({0: 98.0, 1: 0.0022, 2: 0.0019, 3: 0.0016}, {1: 16, 2: 12, 3: 6})
    )  # as's evidence run
    backlog = tb.table_b_of(captured, log, 3)
    assert (backlog["steady"], backlog["sample"], backlog["window_step_class"]) == (
        False,
        "cold_start_diagnostic",
        "cold_start_backlog",
    )
    assert kineto_window.waited_steps(log.read_text(), 1.0) == [
        0
    ]  # no step after step 0 waited: the watcher opens no window
    log.write_text(evidence_log({0: 98.0, 1: 0.002, 2: 0.002, 3: 31.0, 4: 28.0}))
    steady = tb.table_b_of(captured, log, 3)
    assert (steady["steady"], steady["sample"], steady["window_step_class"]) == (
        True,
        "steady_state",
        "rollout_bound",
    )
    assert kineto_window.waited_steps(log.read_text(), 1.0) == [0, 3, 4]
    # the engines out-produce the trainer: no step waits, the buffer is full step after step (train_bound)
    log.write_text(
        evidence_log(dict.fromkeys(range(1, 8), 0.002) | {0: 98.0}, dict.fromkeys(range(1, 8), 16))
    )
    bound = tb.table_b_of({**captured, "window_in_step": 5}, log, 3)
    assert (bound["steady"], bound["window_step_class"]) == (True, "train_bound")
    assert (
        tb.table_b_of({"status": "NO_STEADY_STEP"}, log, 3)["steady"] is None
        and tb.table_b_of(None, log, 3) is None
    )


def test_the_watcher_waits_for_a_step_that_waited_and_says_so_when_none_did(tmp_path):
    from rl_e2e.runners import kineto_window

    log = tmp_path / "run.log"
    log.write_text("(CommandActor pid=1) python3 -m sglang.launch_server --host 127.0.0.1 --port 1\n"
                   + evidence_log({0: 98.0, 1: 0.002, 2: 0.002, 3: 0.002}))  # fmt: skip
    (tmp_path / "ended").write_text("")
    rc = kineto_window.main(["--log", str(log), "--after-step", "2", "--steady-rollout-s", "1.0", "--trace-dir", str(tmp_path / "t"),
                             "--summary-out", str(tmp_path / "k.json"), "--stop-file", str(tmp_path / "ended"), "--poll-s", "0.05"])  # fmt: skip
    summary = json.loads((tmp_path / "k.json").read_text())
    assert rc == 1 and summary["status"] == "NO_STEADY_STEP" and summary["steps_that_waited"] == [0]


def test_the_data_order_on_record_is_what_miles_ran_with(tmp_path):
    """R1-5: Miles shuffles unless told --no-rollout-shuffle; the runner now tells it, and a run's record carries the
    order Miles took (from its own dump of its arguments), beside the one that was asked for."""
    runner = (ROOT / "runners" / "run_miles_grpo.sh").read_text()
    assert "cmd+=(--no-rollout-shuffle)" in runner and 'cmd+=(--rollout-seed "${ROLLOUT_SEED}")' in runner
    log = tmp_path / "arm.log"
    log.write_text("(x pid=1)   rollout_seed .................................... 42\n(x pid=1)   rollout_shuffle ................................. True\n"
                   "(x pid=1)   seed ............................................ 1234\n(x pid=1)   eval_seed ..... 7\n")  # fmt: skip
    assert tb.effective_data_order(log.read_text()) == {
        "rollout_shuffle": True,
        "rollout_seed": 42,
        "seed": 1234,
    }
    asked = {"rollout_shuffle": False, "rollout_seed": 42}
    order = tb.data_order_of(asked, {"log": str(log)}, 1234)
    assert (
        order["match"] is False
        and order["differing"] == ["rollout_shuffle"]
        and order["effective"]["rollout_shuffle"] is True
    )
    assert (
        tb.data_order_of({"rollout_shuffle": True, "rollout_seed": 42}, {"log": str(log)}, 1234)["match"]
        is True
    )
    assert (
        tb.data_order_of({}, {"log": str(tmp_path / "none.log")}, 1234)["match"] is False
    )  # not said by the log: not a match
    env = tb.runner_env({"local": "l", "out": "o", "model_name": "m", "miles_model_key": "k", "max_response_len": 8192, "aklr_root": "/a",
                         "plugins_base": "b", "sites": [], "aiter_mode": "image", "rollout_shuffle": True, "rollout_seed": 42},
                        name="n", enable=False, steps=2, seed=1234, trace="plugin")  # fmt: skip
    assert (env["ROLLOUT_SHUFFLE"], env["ROLLOUT_SEED"], env["SEED"]) == ("1", "42", "1234")
    inputs = tb.run_inputs(tb.group_of(tb.load_config(CONFIG), "qwen35-35b-a3b"), order)
    assert (
        inputs["rollout_shuffle"] is True
        and inputs["data_order_as_requested"] is False
        and len(inputs["miles_recipe_sha256"]) == 64
    )


@pytest.mark.skipif(not HEADLESS.is_file(), reason="no headless Chromium on this machine")
@pytest.mark.parametrize("tab", ["e2e", "sweep", "health", "env", "runs"])
def test_the_page_renders_the_published_data_without_an_object_shown_as_text(published, tmp_path, tab):
    """R1-13: an HTTP 200 and a silent console do not show a value rendered as [object Object] or undefined."""
    page = tmp_path / "page"
    page.mkdir()
    (page / "index.html").write_text((ROOT / "site" / "index.html").read_text())
    (page / "data.js").write_text((published.docs / "data.js").read_text())
    done = subprocess.run([str(HEADLESS), "--no-sandbox", "--disable-gpu", "--virtual-time-budget=3000", "--dump-dom",
                           f"file://{page}/index.html#{tab}"], capture_output=True, text=True, timeout=120)  # fmt: skip
    dom = (
        done.stdout.split("<script", 1)[0] + done.stdout.rsplit("</script>", 1)[-1]
    )  # what is shown, not the page's own code
    assert "AKLR-RL" in dom and len(dom) > 2000
    for bad in ("[object Object]", "undefined", "NaN"):
        assert bad not in dom, (tab, bad)
    if tab == "sweep":
        assert "false positives under the committed" in dom
