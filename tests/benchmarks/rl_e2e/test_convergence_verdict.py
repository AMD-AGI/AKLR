# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The L4 convergence verdict (rl_e2e/convergence_verdict.py) on a CPU: the five rules P1 to P5 at their edges,
that they exclude each other and leave no run out, the paired statistics, Time-to-Target-Score apart from the
state, the baselines' store, and the command line on a run made by the tests' stand-in for Miles.

    python3 -m pytest tests/benchmarks/rl_e2e/test_convergence_verdict.py -q
"""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"
from rl_e2e import convergence_verdict as cv

STATES = {cv.PASS, cv.FAIL, cv.CALIBRATING, cv.RECHECK}
N_PROBLEMS = {"aime2024": 30, "math500_100": 100}


# ------------------------------------------------------------------ made-up runs


def per_problem(correct: int, *, shift: int = 0) -> dict:
    """130 problems of which `correct` are right: the first ones, rotated by `shift` (which problems, not how many)."""
    flat = [1] * correct + [0] * (130 - correct)
    flat = flat[-shift:] + flat[:-shift] if shift else flat
    return {"aime2024": flat[:30], "math500_100": flat[30:]}


def run(*, correct: int = 65, reward: float = 0.50, seed: int = 9, steps: int = 50, shift: int = 0, run_id: str = "candidate",
        early: tuple[int, ...] = (40, 55), **over) -> dict:  # fmt: skip
    """A finished 50-step run as load_run() gives it: evals after 0, 25 and 50 steps, a flat reward tail."""
    points = [{"steps_trained": s, "rollout_id": max(s - 1, 0), "problems": 130, "correct": c, "accuracy": c / 130,
               "by_dataset": {}, "no_reward": 0, "truncated": 0, "at": None, "wall_s": 100.0 + 90.0 * s}
              for s, c in zip((0, 25, steps), (*early, correct))]  # fmt: skip
    base = {
        "run_id": run_id, "arm": "on", "seed": seed, "steps_wanted": steps, "steps_done": steps, "rc": 0, "parse_rc": 0,
        "abs_diff_mean": 0.0066, "abs_diff_max": 0.0075, "kl_mean": 0.00023, "kl_max": 0.00027,
        "not_finite_in_run_json": 0, "oom_lines": 0, "not_finite_metrics": 0,
        "reward_by_step": [0.07] * (steps - 20) + [reward] * 20, "reward_tail_steps": 20, "reward_tail_mean": reward,
        "eval_points": points,
        "eval_final": {"steps_trained": steps, "accuracy": correct / 130, "problems": 130, "correct": correct,
                       "per_problem": per_problem(correct, shift=shift)},
        "eval_problems_expected": 130,
    }  # fmt: skip
    return base | over


def baselines(scores=(64, 65, 66), rewards=(0.49, 0.50, 0.51)) -> list[dict]:
    return [run(correct=c, reward=r, seed=1234 + 1111 * i, run_id=f"baseline_{i}", arm="off")
            for i, (c, r) in enumerate(zip(scores, rewards))]  # fmt: skip


def judged(candidate: dict, base: list[dict] | None = None, **kwargs) -> dict:
    return cv.judge(
        candidate,
        baselines() if base is None else base,
        {"bootstrap_draws": 2000, "target_score": 0.45},
        **kwargs,
    )


# three baselines at 64, 65, 66 of 130: mean 0.5, sd 1/130; T = max(2 sd, 0.05) = 0.05
EVAL_MEAN, EVAL_T = 65 / 130, 0.05
REWARD_MEAN, REWARD_T = 0.50, 0.02  # sd 0.01: 2 sd = 0.02 = delta_biz


# ------------------------------------------------------------------ P1


@pytest.mark.parametrize(("change", "said"), [
    ({"rc": 1}, "exit code 1"),
    ({"steps_done": 37}, "interrupted: 37 of 50"),
    ({"oom_lines": 2}, "out of memory"),
    ({"not_finite_metrics": 1}, "not a finite number"),
    ({"not_finite_in_run_json": 3}, "not a finite number"),
    ({"abs_diff_mean": 0.010}, "abs_diff 0.01 is at or above the red line 0.01"),
    ({"kl_mean": 0.0005}, "train_rollout_kl 0.0005 is at or above the red line 0.0005"),
    ({"abs_diff_mean": None}, "abs_diff was not measured"),
    ({"eval_final": None}, "the fixed eval has no result"),
    ({"reward_tail_mean": None}, "reward of the last steps was not measured"),
    ({"parse_rc": 2}, "did not parse"),
])  # fmt: skip
def test_a_hard_red_line_fails_whatever_the_baselines_say(change, said):
    for base in ([], baselines()[:1], baselines()):
        verdict = judged(run(correct=70, reward=0.6) | change, base)
        assert (verdict["state"], verdict["priority"]) == (cv.FAIL, "P1"), verdict["why"]
        assert any(said in why for why in verdict["why"]), verdict["why"]


def test_just_under_the_red_lines_is_not_p1():
    verdict = judged(run(abs_diff_mean=0.00999, kl_mean=0.000499))
    assert verdict["priority"] == "P4" and verdict["state"] == cv.PASS


def test_an_eval_of_other_problems_or_not_at_the_last_step_is_a_red_line():
    short = run()
    short["eval_final"] = {**short["eval_final"], "problems": 100}
    assert any("100 problems, the fixed set 130" in why for why in judged(short)["why"])
    early = run()
    early["eval_final"] = {**early["eval_final"], "steps_trained": 25}
    verdict = judged(early)
    assert verdict["priority"] == "P1" and any(
        "after 25 steps, not after the run's 50" in why for why in verdict["why"]
    )


def test_every_red_line_crossed_is_named():
    verdict = judged(run(rc=137, steps_done=12, oom_lines=1, kl_mean=0.001))
    assert len(verdict["why"]) >= 4


# ------------------------------------------------------------------ P2


def test_the_first_golden_baseline_is_calibrating_one_of_three():
    verdict = judged(run(arm="off", seed=1234), [], role="baseline")
    assert (verdict["state"], verdict["priority"], verdict["baselines"]["label"]) == (
        cv.CALIBRATING,
        "P2",
        "1/3",
    )
    assert verdict["comparison"] is None and verdict["band"] is None and verdict["exit_code"] == 4


def test_a_candidate_before_any_baseline_is_calibrating_zero_of_three():
    verdict = judged(run(), [])
    assert (verdict["state"], verdict["baselines"]["label"]) == (cv.CALIBRATING, "0/3")


def test_with_one_or_two_baselines_a_run_is_paired_with_one_and_no_band_is_drawn():
    for n in (1, 2):
        verdict = judged(run(correct=64), baselines()[:n])
        assert (verdict["state"], verdict["priority"]) == (cv.CALIBRATING, "P2")
        assert verdict["band"] is None and verdict["comparison"]["eval"]["problems"] == 130
        assert verdict["baselines"]["label"] == f"{n}/3"
    second = judged(run(correct=64, arm="off", seed=2345), baselines()[:1], role="baseline")
    assert second["baselines"]["label"] == "2/3"


def test_a_loss_whose_interval_ends_below_minus_delta_fails_without_a_band():
    # 20 of the reference's 65 right answers lost, none gained: -0.154, interval far below -0.05
    verdict = judged(run(correct=45), baselines()[:1])
    assert (verdict["state"], verdict["priority"]) == (cv.FAIL, "P2")
    compared = verdict["comparison"]["eval"]
    assert compared["lost"] == 19 and compared["gained"] == 0 and compared["ci95"][1] < -0.05
    assert compared["mcnemar_p"] < 0.001
    failed_baseline = judged(run(correct=45, arm="off", seed=2345), baselines()[:1], role="baseline")
    assert (
        failed_baseline["state"] == cv.FAIL and failed_baseline["baselines"]["label"] == "1/3"
    )  # not counted


def test_a_small_loss_whose_interval_reaches_minus_delta_stays_calibrating():
    verdict = judged(run(correct=60), baselines()[:1])  # -0.031, interval about [-0.07, -0.0]
    assert verdict["state"] == cv.CALIBRATING and verdict["comparison"]["eval"]["ci95"][1] >= -0.05


def test_the_reference_is_the_baseline_of_the_same_seed_else_the_latest():
    base = baselines()[:2]
    assert judged(run(seed=1234), base)["comparison"]["reference"] == "baseline_0"
    assert judged(run(seed=1234), base)["comparison"]["same_seed"] is True
    assert judged(run(seed=777), base)["comparison"]["reference"] == "baseline_1"


def test_the_reward_of_the_last_steps_is_reported_and_alarms_without_failing_p2():
    verdict = judged(run(correct=65, reward=0.40), baselines()[:1])
    reward = verdict["comparison"]["reward"]
    assert verdict["state"] == cv.CALIBRATING and reward["alarm"] is True
    assert reward["mean_step_diff"] == pytest.approx(0.40 - 0.49) and reward["steps_below_reference"] == 20


# ------------------------------------------------------------------ P3 / P4 / P5


def test_the_band_is_the_baselines_mean_and_the_larger_of_two_sd_and_delta():
    band = judged(run())["band"]
    assert band["eval"]["mean"] == pytest.approx(EVAL_MEAN) and band["eval"]["T"] == pytest.approx(EVAL_T)
    assert band["eval"]["pass_line"] == pytest.approx(EVAL_MEAN - EVAL_T)
    assert band["eval"]["severe_line"] == pytest.approx(EVAL_MEAN - 1.5 * EVAL_T)
    assert band["reward"]["T"] == pytest.approx(REWARD_T) and band["reward"]["sd"] == pytest.approx(0.01)
    wide = cv.band_of([0.40, 0.50, 0.60], 0.05, 1.5)  # sd 0.1: 2 sd = 0.2 beats delta
    assert wide["T"] == pytest.approx(0.2) and wide["severe_line"] == pytest.approx(0.5 - 0.3)


@pytest.mark.parametrize(("correct", "reward", "state", "priority"), [
    (65, 0.50, cv.PASS, "P4"),            # at the mean
    (59, 0.50, cv.PASS, "P4"),            # 0.4538: above the pass line 0.45
    (58, 0.50, cv.RECHECK, "P5"),         # 0.4462: under the pass line, above the severe line 0.425
    (56, 0.50, cv.RECHECK, "P5"),         # 0.4308
    (55, 0.50, cv.FAIL, "P3"),            # 0.4231: under the severe line
    (65, 0.4801, cv.PASS, "P4"),          # reward at the pass line 0.48
    (65, 0.4799, cv.RECHECK, "P5"),
    (65, 0.4701, cv.RECHECK, "P5"),       # above the severe line 0.47
    (65, 0.4699, cv.FAIL, "P3"),
    (58, 0.46, cv.FAIL, "P3"),            # eval at the edge, reward severe: severe wins
    (100, 0.90, cv.PASS, "P4"),           # better than every baseline
])  # fmt: skip
def test_the_band_gives_pass_recheck_or_fail_at_its_lines(correct, reward, state, priority):
    verdict = judged(run(correct=correct, reward=reward))
    assert (verdict["state"], verdict["priority"]) == (state, priority), verdict["why"]


def test_exactly_on_a_line_the_run_is_on_the_better_side():
    # pass line: >= passes; severe line: only below it is severe
    base = [
        run(correct=c, reward=r, seed=i, run_id=f"b{i}", arm="off")
        for i, (c, r) in enumerate(((60, 0.5), (65, 0.5), (70, 0.5)))
    ]
    band = cv.band_of([60 / 130, 65 / 130, 70 / 130], 0.05, 1.5)
    on_pass = run(correct=65, reward=0.5)
    on_pass["eval_final"] = {**on_pass["eval_final"], "accuracy": band["pass_line"]}
    assert cv.judge(on_pass, base, {"bootstrap_draws": 200})["state"] == cv.PASS
    on_severe = run(correct=65, reward=0.5)
    on_severe["eval_final"] = {**on_severe["eval_final"], "accuracy": band["severe_line"]}
    assert cv.judge(on_severe, base, {"bootstrap_draws": 200})["state"] == cv.RECHECK


def test_a_re_run_that_lands_at_the_edge_again_fails_and_one_that_recovers_passes():
    first = judged(run(correct=57))
    assert first["state"] == cv.RECHECK and first["exit_code"] == 3
    again = judged(run(correct=57, seed=10), is_recheck=True, recheck_of="candidate")
    assert (again["state"], again["priority"]) == (cv.FAIL, "P5") and "re-run of candidate" in " ".join(
        again["why"]
    )
    assert judged(run(correct=64, seed=10), is_recheck=True)["state"] == cv.PASS
    assert judged(run(correct=40, seed=10), is_recheck=True)["priority"] == "P3"


def test_every_run_gets_exactly_one_state_by_exactly_one_rule():
    """A grid over what the rules look at: each run is given one of the four states by one of the five rules, the
    rule is the first that applies, and each rule gives only its own states."""
    allowed = {
        "P1": {cv.FAIL},
        "P2": {cv.FAIL, cv.CALIBRATING},
        "P3": {cv.FAIL},
        "P4": {cv.PASS},
        "P5": {cv.RECHECK, cv.FAIL},
    }
    seen = set()
    grid = itertools.product((0, 1, 2, 3), (40, 55, 57, 59, 65, 80), (0.40, 0.4699, 0.475, 0.48, 0.55),
                             (0, 1), (0.0066, 0.011), (False, True))  # fmt: skip
    for n, correct, reward, rc, abs_diff, recheck in grid:
        verdict = judged(
            run(correct=correct, reward=reward, rc=rc, abs_diff_mean=abs_diff),
            baselines()[:n],
            is_recheck=recheck,
        )
        assert verdict["state"] in STATES and verdict["state"] in allowed[verdict["priority"]]
        red = rc != 0 or abs_diff >= 0.010
        if red:
            assert verdict["priority"] == "P1"
        elif n < 3:
            assert verdict["priority"] == "P2"
        else:
            assert verdict["priority"] in ("P3", "P4", "P5")
            severe = correct / 130 < EVAL_MEAN - 1.5 * EVAL_T or reward < REWARD_MEAN - 1.5 * REWARD_T
            passes = correct / 130 >= EVAL_MEAN - EVAL_T and reward >= REWARD_MEAN - REWARD_T
            assert verdict["priority"] == ("P3" if severe else "P4" if passes else "P5")
        assert (
            verdict["pass"] is (verdict["state"] == cv.PASS)
            and verdict["exit_code"] == cv.EXIT[verdict["state"]]
        )
        seen.add((verdict["priority"], verdict["state"]))
    assert seen == {("P1", cv.FAIL), ("P2", cv.FAIL), ("P2", cv.CALIBRATING), ("P3", cv.FAIL), ("P4", cv.PASS),
                    ("P5", cv.RECHECK), ("P5", cv.FAIL)}  # fmt: skip


# ------------------------------------------------------------------ Time-to-Target-Score


def test_time_to_target_is_the_first_eval_at_the_target_and_apart_from_the_state():
    reached = judged(run(correct=65, early=(40, 60)))["time_to_target"]  # 60 / 130 = 0.4615 at step 25
    assert reached == {
        "state": cv.REACHED,
        "target_score": 0.45,
        "step": 25,
        "wall_s": 100.0 + 90.0 * 25,
        "score": 60 / 130,
    }
    late = judged(run(correct=65, early=(40, 50)))["time_to_target"]
    assert late["state"] == cv.REACHED and late["step"] == 50
    never = judged(run(correct=58, early=(40, 50)))
    assert never["time_to_target"] == {
        "state": cv.NOT_REACHED,
        "target_score": 0.45,
        "best_score": 58 / 130,
        "best_at_step": 50,
    }
    assert never["state"] == cv.RECHECK  # not reached is not a failure: the state is the band's
    # a run that passes its band may still not reach a target set above it, and a failed run may have reached it
    high = cv.judge(run(correct=65), baselines(), {"bootstrap_draws": 200, "target_score": 0.9})
    assert high["state"] == cv.PASS and high["time_to_target"]["state"] == cv.NOT_REACHED
    failed = judged(run(correct=65, early=(40, 60), rc=1))
    assert failed["state"] == cv.FAIL and failed["time_to_target"]["state"] == cv.REACHED
    assert cv.judge(run(), baselines(), {"bootstrap_draws": 200})["time_to_target"]["state"] == "NO_TARGET"


# ------------------------------------------------------------------ statistics


def test_mcnemar_is_the_exact_binomial_test_of_the_problems_that_differ():
    assert cv.mcnemar_exact(0, 0) == 1.0
    assert cv.mcnemar_exact(5, 5) == 1.0
    assert cv.mcnemar_exact(0, 5) == pytest.approx(2 * 0.5**5)
    assert cv.mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 2**10)
    assert cv.mcnemar_exact(9, 1) == cv.mcnemar_exact(1, 9)


def test_the_bootstrap_interval_holds_the_mean_and_is_the_same_each_time():
    diffs = [0.0] * 100 + [-1.0] * 20 + [1.0] * 10
    first = cv.bootstrap_ci(diffs, draws=2000, seed=1)
    assert first["mean"] == pytest.approx(-10 / 130) and first["lo"] < first["mean"] < first["hi"]
    assert first == cv.bootstrap_ci(diffs, draws=2000, seed=1)
    # the means of 0 / 1 differences lie on a grid of 1 / n: another seed moves an end by whole steps of it at most
    other = cv.bootstrap_ci(diffs, draws=2000, seed=2)
    assert abs(other["lo"] - first["lo"]) <= 2 / 130 and abs(other["hi"] - first["hi"]) <= 2 / 130
    # its width is that of the normal approximation, within the bootstrap's own noise
    sd = math.sqrt(sum((d - first["mean"]) ** 2 for d in diffs) / len(diffs))
    assert (first["hi"] - first["lo"]) == pytest.approx(2 * 1.96 * sd / math.sqrt(len(diffs)), rel=0.15)
    same = cv.bootstrap_ci([0.0] * 130, draws=200, seed=1)
    assert (same["lo"], same["hi"]) == (0.0, 0.0)


def test_two_runs_are_paired_only_on_the_same_problems():
    other = run()
    other["eval_final"] = {
        **other["eval_final"],
        "per_problem": {"aime2024": [1] * 30, "math500_100": [1] * 99},
    }
    with pytest.raises(cv.InputError):
        cv.paired(run(), other)
    # the same count right on other problems is a difference problem by problem and none in the mean
    compared = cv.compare_with(
        run(correct=65, shift=10), run(correct=65, run_id="ref"), {**cv.DEFAULTS, "bootstrap_draws": 500}
    )
    assert compared["eval"]["diff"] == 0 and compared["eval"]["gained"] == compared["eval"]["lost"] == 10


# ------------------------------------------------------------------ the score file and the store


def score_lines(rollout: int, right: dict[str, list[int]], at: str = "2026-12-20T10:00:00Z") -> list[str]:
    return [json.dumps({"rollout_id": rollout, "dataset": d, "index": i, "problem": i, "reward": r, "truncated": False,
                        "response_len": 10, "at": at}) for d, values in right.items() for i, r in enumerate(values)]  # fmt: skip


def test_the_eval_before_training_is_step_zero_and_an_eval_under_rollout_k_is_after_k_plus_one_steps(
    tmp_path,
):
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join([*score_lines(0, {"aime2024": [0, 1], "math500_100": [1, 1, 0]}),
                               *score_lines(24, {"aime2024": [1, 1], "math500_100": [1, 1, 0]}),
                               *score_lines(49, {"aime2024": [1, 1], "math500_100": [1, 1, None]})]) + "\n")  # fmt: skip
    points = cv.read_scores(path)
    assert [p["steps_trained"] for p in points] == [0, 25, 50]
    assert [p["correct"] for p in points] == [3, 4, 4] and points[2]["no_reward"] == 1
    assert points[0]["per_problem"] == {"aime2024": [0, 1], "math500_100": [1, 1, 0]}
    assert points[1]["by_dataset"]["aime2024"] == {"n": 2, "correct": 2, "accuracy": 1.0}
    # an eval after the first step is logged under rollout 0 again: the second pass under it is one step
    path.write_text(
        "\n".join([*score_lines(0, {"aime2024": [0]}), *score_lines(0, {"aime2024": [1]})]) + "\n"
    )
    assert [p["steps_trained"] for p in cv.read_scores(path)] == [0, 1]


def test_a_band_takes_one_baseline_a_seed_and_another_image_is_another_band():
    record = {"model_id": "m", "image_digest": "sha256:a", "aiter_mode": "stack", "aiter_sha": "1", "steps_wanted": 50,
              "eval": {"sha256": "e", "settings": {"temperature": 0.0}}}  # fmt: skip
    key = cv.band_key(record, {"recipe_sha256": "r"})
    store = cv.load_store(None)
    first = run(arm="off", seed=1234, run_id="b0")
    cv.register(store, key, cv.baseline_entry(first, judged(first, [], role="baseline"), "v.json"), 3)
    with pytest.raises(cv.InputError, match="already a baseline"):
        cv.register(store, key, cv.baseline_entry(first, judged(first, [], role="baseline"), "v.json"), 3)
    with pytest.raises(cv.InputError, match="seed 1234"):
        cv.register(
            store, key, cv.baseline_entry(run(arm="off", seed=1234, run_id="b1"), judged(first, []), None), 3
        )
    cv.register(
        store, key, cv.baseline_entry(run(arm="off", seed=2345, run_id="b1"), judged(first, []), None), 3
    )
    assert len(store["bands"][cv.band_id(key)]["runs"]) == 2
    for change in (
        {"image_digest": "sha256:b"},
        {"steps_wanted": 100},
        {"eval": {"sha256": "other", "settings": {}}},
    ):
        assert cv.band_id(cv.band_key(record | change, {"recipe_sha256": "r"})) != cv.band_id(key)
    assert cv.band_id(cv.band_key(record, {"recipe_sha256": "another recipe"})) != cv.band_id(key)


def test_the_recipes_settings_are_the_verdicts():
    settings = cv.recipe_settings(ROOT / "recipes" / "rl_e2e.yaml", "qwen35-35b-a3b")
    assert settings["baselines_needed"] == 3 and settings["reward_tail_steps"] == 20
    assert (settings["max_abs_diff"], settings["max_kl"], settings["severe_factor"]) == (0.010, 0.0005, 1.5)
    assert (
        settings["delta_biz_eval"] > 0
        and settings["delta_biz_reward"] > 0
        and len(settings["recipe_sha256"]) == 64
    )


# ------------------------------------------------------------------ the command line, on the stand-in's run


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "g3_pair_20261216"


def stub_run(tmp_path: Path, *, seed: int, scores: dict, steps: int = 12, rc: int = 0, shuffle: bool = True,
             config: Path | None = None) -> Path:  # fmt: skip
    """rl_e2e/run_track_b.py convergence with tests/benchmarks/rl_e2e/fakes' runner: the 2026-12-16 G3 pair's AKLR-off log as the run's 12 steps."""
    out = tmp_path / f"run_seed{seed}"
    out.mkdir()
    (out / "mem_monitor_test.csv").write_text((FIXTURE / "mem_monitor.csv.txt").read_text())
    (tmp_path / f"scores_{seed}.json").write_text(json.dumps(scores))
    name = f"l4_aklr_off_seed{seed}"
    # the head of a Miles log: its dump of the arguments it parsed (the data order a band is of)
    log = tmp_path / f"off_{seed}.log"
    log.write_text(f"  rollout_seed ......... 42\n  rollout_shuffle ......... {shuffle}\n  seed ......... {seed}\n"
                   + (FIXTURE / "g3_aklr_off.log.txt").read_text())  # fmt: skip
    sets = tmp_path / "eval_sets"
    if not sets.exists():
        make_eval_sets(sets)
    done = subprocess.run(
        [sys.executable, str(ROOT / "run_track_b.py"), "convergence", "--arm", "off", "--seed", str(seed),
         "--steps", str(steps), "--out", str(out), "--local", str(tmp_path / "local"), "--aklr-root", "/none",
         "--aklr-sha", "3b46035b2dbe389d314cbfc44d00757bc6498827", "--aiter-mode", "stack", "--aiter-sha", "1bba3f6f",
         "--image-digest", "sha256:test", "--eval-dir", str(sets), "--config", str(config or tmp_path / "rl_e2e.yaml"),
         "--runner", str(Path(__file__).resolve().parent / "fakes" / "miles_runner_stub.sh"), "--stamp", "20261220", "--node", "mi355x-test"],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent / "fakes"), "STUB_LOG_OFF": str(log),
             "STUB_EVAL_SCORES": str(tmp_path / f"scores_{seed}.json"), f"STUB_RC_{name}": str(rc),
             f"STUB_WINDOW_{name}": "1797410956,1797412560"},
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == (0 if rc == 0 else 1), done.stdout + done.stderr
    return out / "l4" / "convergence_run.json"


def make_eval_sets(directory: Path) -> None:
    """A fixed eval of 8 + 4 made-up problems with its manifest, and a config that names it (beside the directory)."""
    import yaml
    from rl_e2e import eval_sets

    directory.mkdir()
    sets = []
    for name, file, count in (("math500_100", "math500_100.jsonl", 8), ("aime2024", "aime-2024.jsonl", 4)):
        (directory / file).write_text("".join(json.dumps({"prompt": [{"role": "user", "content": f"{name} {i}"}],
                                                         "label": str(i)}) + "\n" for i in range(count)))  # fmt: skip
        sets.append(
            {"name": name, "file": file, "problems": count, "sha256": eval_sets.sha256_file(directory / file)}
        )
    manifest = {
        "schema": eval_sets.MANIFEST_SCHEMA,
        "name": "test_eval",
        "problems": 12,
        "sha256": eval_sets.set_digest(sets),
        "sets": sets,
    }
    (directory.parent / "manifest.json").write_text(json.dumps(manifest))
    config = yaml.safe_load((ROOT / "recipes" / "rl_e2e.yaml").read_text())
    config["models"]["qwen35-35b-a3b"]["convergence"]["eval"]["sets"] = str(
        directory.parent / "manifest.json"
    )
    config["models"]["qwen35-35b-a3b"]["convergence"]["target_score"] = 0.5
    (directory.parent / "rl_e2e.yaml").write_text(yaml.safe_dump(config))


def scores(first: list[int], last: list[int], steps: int = 12) -> dict:
    split = lambda flat: {"math500_100": flat[:8], "aime2024": flat[8:]}  # noqa: E731
    return {"0": split(first), str(steps - 1): split(last)}


def verdict_of(tmp_path: Path, record: Path, *flags: str) -> tuple[int, dict]:
    out = record.parent / "verdict.json"
    out.unlink(missing_ok=True)  # a verdict left by an earlier call is not this one's
    done = subprocess.run(
        [sys.executable, str(ROOT / "convergence_verdict.py"), "judge", "--record", str(record),
         "--config", str(tmp_path / "rl_e2e.yaml"), "--baselines", str(tmp_path / "baselines.json"), "--out-json", str(out), *flags],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    return done.returncode, json.loads(out.read_text()) if out.exists() else {"stderr": done.stderr}


def test_the_red_lines_of_the_log_are_counted_on_the_whole_log_where_the_run_was(tmp_path):
    """What comes back from a node is the log's tail: an out-of-memory line early in a long run is not in it. The
    run counts them on the whole log into its record, and the verdict reads the record."""
    right = [1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0]
    record = stub_run(tmp_path, seed=1234, scores=scores([1] * 5 + [0] * 7, right))
    made = json.loads(record.read_text())
    assert made["log_scan"]["oom_lines"] == 0 and made["log_scan"]["not_finite_metrics"] == 0
    assert made["log_scan"]["log_bytes"] > 0
    rc, verdict = verdict_of(tmp_path, record, "--role", "baseline")
    assert verdict["state"] != cv.FAIL
    # the same run with an out-of-memory line the tail no longer holds: the record says so, the log does not
    record.write_text(json.dumps(made | {"log_scan": made["log_scan"] | {"oom_lines": 1}}))
    rc, verdict = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert rc == 1 and verdict["state"] == cv.FAIL and "out of memory" in " ".join(verdict["why"])
    assert verdict["registered_as_baseline"] is False
    # neither a scan nor a log: nothing is judged, and no baseline is registered
    bare = {k: v for k, v in made.items() if k != "log_scan"} | {"log": str(tmp_path / "no_such.log")}
    record.write_text(json.dumps(bare))
    record.with_name(Path(made["log"]).name).unlink(missing_ok=True)
    Path(made["log"]).unlink(missing_ok=True)
    rc, said = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert rc == 2 and "P1 cannot be judged" in said["stderr"]
    # a scan that does not read is refused, not taken for a clean one
    record.write_text(json.dumps(made | {"log_scan": {"oom_lines": None}}))
    rc, said = verdict_of(tmp_path, record, "--role", "baseline")
    assert rc == 2 and "log_scan does not read" in said["stderr"]


def test_golden_baselines_are_registered_one_to_three_and_then_a_run_is_held_to_their_band(tmp_path):
    right = [1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0]  # 7 of 12
    for count, seed in enumerate((1234, 2345, 3456), start=1):
        record = stub_run(tmp_path, seed=seed, scores=scores([1] * 5 + [0] * 7, right))
        rc, verdict = verdict_of(tmp_path, record, "--role", "baseline", "--register")
        assert (rc, verdict["state"], verdict["priority"]) == (4, cv.CALIBRATING, "P2"), verdict
        assert verdict["baselines"]["label"] == f"{count}/3" and verdict["registered_as_baseline"] is True
        assert verdict["eval"]["final_step"] == 12 and verdict["eval"]["final_accuracy"] == pytest.approx(
            7 / 12
        )
        assert verdict["reward"]["tail_mean"] == pytest.approx(0.0629, abs=1e-3)  # the fixture's 12 steps
        assert verdict["time_to_target"] == {"state": cv.REACHED, "target_score": 0.5, "step": 12, "score": 7 / 12,
                                             "wall_s": verdict["time_to_target"]["wall_s"]}  # fmt: skip
    store = json.loads((tmp_path / "baselines.json").read_text())
    (band,) = store["bands"].values()
    assert [r["seed"] for r in band["runs"]] == [1234, 2345, 3456] and band["needed"] == 3
    # a fourth run of the same recipe is held to the band: the same score passes, a collapse is severe
    rc, verdict = verdict_of(tmp_path, stub_run(tmp_path, seed=4567, scores=scores([1] * 5 + [0] * 7, right)))
    assert (rc, verdict["state"], verdict["priority"], verdict["baselines"]["label"]) == (
        0,
        cv.PASS,
        "P4",
        "3/3",
    )
    assert (
        verdict["band"]["eval"]["mean"] == pytest.approx(7 / 12)
        and verdict["registered_as_baseline"] is False
    )
    rc, verdict = verdict_of(
        tmp_path, stub_run(tmp_path, seed=5678, scores=scores([1] * 5 + [0] * 7, [1] + [0] * 11))
    )
    assert (rc, verdict["state"], verdict["priority"]) == (1, cv.FAIL, "P3")


def test_a_run_that_was_cut_short_or_has_no_final_eval_fails_p1_and_is_not_registered(tmp_path):
    record = stub_run(tmp_path, seed=1234, scores=scores([1] * 12, [1] * 12), rc=137)
    rc, verdict = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert (rc, verdict["state"], verdict["priority"]) == (1, cv.FAIL, "P1") and verdict[
        "registered_as_baseline"
    ] is False
    assert not (tmp_path / "baselines.json").exists()
    record = stub_run(tmp_path, seed=2345, scores={"0": {"math500_100": [1] * 8, "aime2024": [0] * 4}})
    rc, verdict = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert (verdict["state"], verdict["priority"]) == (cv.FAIL, "P1")
    assert any("after 0 steps, not after the run's 12" in why for why in verdict["why"])


def test_the_recheck_flag_takes_only_a_verdict_that_asked_for_one(tmp_path):
    record = stub_run(tmp_path, seed=1234, scores=scores([1] * 12, [1] * 12))
    rc, verdict = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert verdict["state"] == cv.CALIBRATING
    rc, said = verdict_of(tmp_path, record, "--recheck-of", str(record.parent / "verdict.json"))
    assert rc == 2  # the verdict named is BASELINE_CALIBRATING, not NEEDS_RECHECK (and it is this same run)
    rc, said = verdict_of(tmp_path, record, "--register")
    assert rc == 2  # --register goes with --role baseline


# ------------------------------------------------------------------ Agent Review round 1


def test_a_step_counts_only_with_its_training_record(tmp_path):
    """R1-10: the parser makes a row for a step as soon as its rollout is logged. A run cut in its last step has the
    row and no training in it: the step is not done, and such a run is no golden baseline."""
    rows = [{"step": n, "step_time_s": 90.0, "abs_diff": 0.0066, "train_rollout_kl": 0.00023, "grad_norm": 0.07, "raw_reward": 0.5}
            for n in range(50)]  # fmt: skip
    record = {
        "run_id": "r",
        "arm": "off",
        "seed": 1,
        "steps_wanted": 50,
        "rc": 0,
        "parse_rc": 0,
        "eval": {"problems": 130},
    }
    points = [{"steps_trained": 50, "rollout_id": 49, "problems": 130, "correct": 90, "accuracy": 90 / 130, "by_dataset": {},
               "no_reward": 0, "truncated": 0, "at": None, "per_problem": per_problem(90)}]  # fmt: skip

    def judged_rows(rows: list[dict]) -> dict:
        run_json = {
            "per_step": rows,
            "health_metrics": {"abs_diff_mean": 0.0066, "train_rollout_kl_mean": 0.00023},
        }
        loaded = cv.load_run(
            record,
            run_json=run_json,
            points=json.loads(json.dumps(points)),
            log_text="",
            settings=cv.DEFAULTS,
        )
        return cv.judge(loaded, [], role="baseline") | {"loaded": loaded}

    whole = judged_rows(rows)
    assert (whole["state"], whole["loaded"]["steps_done"], whole["loaded"]["steps_logged"]) == (
        cv.CALIBRATING,
        50,
        50,
    )
    cut = [dict(r) for r in rows]
    cut[49].update(
        step_time_s=None, abs_diff=None, train_rollout_kl=None, grad_norm=None
    )  # only its rollout was logged
    verdict = judged_rows(cut)
    assert (verdict["state"], verdict["priority"], verdict["loaded"]["steps_done"]) == (cv.FAIL, "P1", 49)
    assert any("interrupted: 49 of 50" in why for why in verdict["why"]) and any(
        "step 49 has no complete training record" in why for why in verdict["why"]
    )
    for missing in ("grad_norm", "raw_reward", "abs_diff"):  # one metric missing in one step in the middle
        holed = [dict(r) for r in rows]
        holed[20][missing] = None
        verdict = judged_rows(holed)
        assert verdict["priority"] == "P1" and any(
            f"step 20 has no complete training record (missing {missing})" in w for w in verdict["why"]
        )
    verdict = judged_rows([r for r in rows if r["step"] != 30])
    assert verdict["priority"] == "P1" and any(
        "steps [30] are not in the log" in why for why in verdict["why"]
    )
    verdict = judged_rows([*rows, dict(rows[10])])
    assert verdict["priority"] == "P1" and any("steps [10] are logged twice" in why for why in verdict["why"])


def test_a_recheck_is_another_run_of_another_seed_of_the_same_candidate_and_band():
    """R1-11"""
    asked = {
        "state": cv.RECHECK,
        "run_id": "first",
        "seed": 9,
        "arm": "on",
        "aklr_sha": "abc",
        "baselines": {"band": "b1"},
    }
    again = run(run_id="second", seed=10, aklr_sha="abc")
    assert cv.recheck_problems(asked, again, "b1") == []
    for change, said in (({"run_id": "first"}, "this same run"), ({"seed": 9}, "this run's seed 9"),
                         ({"aklr_sha": "other"}, "another candidate"), ({"arm": "off"}, "another candidate")):  # fmt: skip
        assert any(said in problem for problem in cv.recheck_problems(asked, again | change, "b1")), change
    assert any(
        "band b1, this run against b2" in problem for problem in cv.recheck_problems(asked, again, "b2")
    )
    assert any(
        "not NEEDS_RECHECK" in problem
        for problem in cv.recheck_problems(asked | {"state": cv.PASS}, again, "b1")
    )


def test_a_band_is_of_the_weights_the_data_the_recipes_content_and_the_data_order():
    """R1-9: a baseline of other weights, another training set, another Miles recipe (the same path, other content) or
    another data order is of another band; a record that does not say them goes into none."""
    inputs = {
        "model_weights_rev": "w",
        "dataset_sha256": "d",
        "miles_recipe_sha256": "m",
        "rollout_shuffle": True,
        "rollout_seed": 42,
    }
    record = {"model_id": "m", "image_digest": "sha256:a", "aiter_mode": "stack", "aiter_sha": "1", "steps_wanted": 50,
              "eval": {"sha256": "e", "settings": {"temperature": 0.0}}, "inputs": inputs}  # fmt: skip
    key = cv.band_key(record, {"recipe_sha256": "r"})
    assert cv.band_problems(key) == [] and all(key[name] == inputs[name] for name in cv.BAND_INPUTS)
    for name, other in (("model_weights_rev", "w2"), ("dataset_sha256", "d2"), ("miles_recipe_sha256", "m2"),
                        ("rollout_shuffle", False), ("rollout_seed", 7)):  # fmt: skip
        assert cv.band_id(
            cv.band_key(record | {"inputs": inputs | {name: other}}, {"recipe_sha256": "r"})
        ) != cv.band_id(key), name
    # the verdict's settings and the seed are not of the band
    assert cv.band_id(
        cv.band_key(record | {"seed": 2345, "run_id": "x"}, {"recipe_sha256": "r", "target_score": 0.9})
    ) == cv.band_id(key)
    bare = cv.band_key({k: v for k, v in record.items() if k != "inputs"}, {"recipe_sha256": "r"})
    assert [p for p in cv.band_problems(bare) if "model_weights_rev" in p] and len(
        cv.band_problems(bare)
    ) == len(cv.BAND_INPUTS)


def test_a_changed_recipe_file_or_data_order_starts_a_new_band_on_the_command_line(tmp_path):
    right = [1] * 7 + [0] * 5
    record = stub_run(tmp_path, seed=1234, scores=scores([1] * 5 + [0] * 7, right))
    rc, first = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert (
        first["baselines"]["label"] == "1/3"
        and json.loads(record.read_text())["inputs"]["rollout_shuffle"] is True
    )
    # the same run in file order (Miles says rollout_shuffle False): not the second baseline of that band
    record = stub_run(tmp_path, seed=2345, scores=scores([1] * 5 + [0] * 7, right), shuffle=False)
    rc, other = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert other["baselines"]["label"] == "1/3" and other["baselines"]["band"] != first["baselines"]["band"]
    assert (
        json.loads(record.read_text())["inputs"]["data_order_as_requested"] is False
    )  # asked for a shuffle, ran without
    # a record without its inputs is refused, not put into a band of unknowns
    bare = json.loads(record.read_text())
    bare.pop("inputs")
    (record.parent / "bare.json").write_text(json.dumps(bare))
    rc, said = verdict_of(tmp_path, record.parent / "bare.json", "--role", "baseline", "--register")
    assert rc == 2
    assert len(json.loads((tmp_path / "baselines.json").read_text())["bands"]) == 2


# ------------------------------------------------------------------ extra eval datasets are no part of the fixed eval


def test_rows_of_a_dataset_that_is_not_of_the_fixed_eval_are_left_out_of_the_points(tmp_path):
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join([*score_lines(0, {"aime2024": [0, 0], "math500_100": [1, 1, 0], "aime2024_dapo_32k": [1, 1]}),
                               *score_lines(49, {"aime2024": [0, 1], "math500_100": [1, 1, 1], "aime2024_dapo_32k": [1, 0]})]) + "\n")  # fmt: skip
    every = cv.read_scores(path)
    assert [p["problems"] for p in every] == [7, 7] and "aime2024_dapo_32k" in every[0]["per_problem"]
    fixed = cv.read_scores(path, ["math500_100", "aime2024"])
    assert [(p["steps_trained"], p["problems"], p["correct"]) for p in fixed] == [(0, 5, 2), (50, 5, 4)]
    assert sorted(fixed[1]["per_problem"]) == ["aime2024", "math500_100"]
    # a file of an extra set alone holds no eval point of the fixed eval
    assert cv.read_scores(path, ["none_of_these"]) == []


def test_the_fixed_eval_is_the_records_datasets_else_the_recipes_manifest(tmp_path):
    make_eval_sets(tmp_path / "eval_sets")
    config = tmp_path / "rl_e2e.yaml"
    record = {"model_id": "qwen35-35b-a3b", "eval": {"datasets": ["math500_100"], "extra_datasets": ["x"]}}
    assert cv.fixed_datasets(record, config) == ["math500_100"]
    # a record written before records named their datasets: the manifest the recipe names
    assert cv.fixed_datasets({"model_id": "qwen35-35b-a3b", "eval": {}}, config) == [
        "math500_100",
        "aime2024",
    ]
    # neither says: every row is taken, as before
    assert cv.fixed_datasets({"model_id": "no-such-model"}, config) is None
    assert cv.fixed_datasets({"model_id": "qwen35-35b-a3b"}, tmp_path / "no_such.yaml") is None


def test_an_extra_eval_dataset_is_configured_under_its_own_name_and_limit_and_a_bad_one_is_refused(tmp_path):
    sys.path.insert(0, str(ROOT / "rl_e2e"))
    from rl_e2e import run_track_b as tb

    make_eval_sets(tmp_path / "eval_sets")
    sets = tmp_path / "eval_sets"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    (sets / "aime-2024-dapo.jsonl").write_text((sets / "aime-2024.jsonl").read_text())
    settings = {"max_response_len": 8192, "extra_datasets": [
        {"name": "aime2024_32k", "file": "aime-2024.jsonl", "max_response_len": 32768},        # a file of the manifest once more
        {"name": "aime2024_dapo_8k", "file": "aime-2024-dapo.jsonl", "max_response_len": 8192},  # a file of its own
    ]}  # fmt: skip
    datasets = tb.eval_config(manifest, sets, settings)["eval"]["datasets"]
    assert [d["name"] for d in datasets] == ["math500_100", "aime2024", "aime2024_32k", "aime2024_dapo_8k"]
    assert [d.get("max_response_len") for d in datasets] == [None, None, 32768, 8192]
    assert datasets[2]["path"] == str(sets / "aime-2024.jsonl") and datasets[3]["path"] == str(
        sets / "aime-2024-dapo.jsonl"
    )
    assert tb.eval_config(manifest, sets, {})["eval"]["datasets"] == datasets[:2]
    for bad in (
        {"name": "aime2024", "file": "aime-2024.jsonl", "max_response_len": 32768},  # a fixed set's name
        {"name": "other", "file": "no-such-file.jsonl", "max_response_len": 32768},
    ):  # a file that is not there
        with pytest.raises(tb.ConfigError):
            tb.eval_config(manifest, sets, {"extra_datasets": [bad]})
    twice = [{"name": "again", "file": "aime-2024.jsonl", "max_response_len": 16384}] * 2
    with pytest.raises(tb.ConfigError):
        tb.eval_config(manifest, sets, {"extra_datasets": twice})


def test_a_run_with_an_extra_eval_dataset_is_judged_on_the_fixed_evals_problems_alone(tmp_path):
    """The milestone recipes' long runs score AIME 2024 once more under another name: the verdict's eval is the 12
    problems of the fixed sets, with the record's own names and, for an older record, with the recipe's manifest."""
    import yaml

    make_eval_sets(tmp_path / "eval_sets")
    config = yaml.safe_load((tmp_path / "rl_e2e.yaml").read_text())
    config["models"]["qwen35-35b-a3b"]["convergence"]["eval"]["extra_datasets"] = [
        {"name": "aime2024_dapo_32k", "file": "aime-2024.jsonl", "max_response_len": 32768}
    ]
    (tmp_path / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    right = [1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0]  # 7 of 12
    both = scores([1] * 5 + [0] * 7, right)
    for rollout in both:
        both[rollout]["aime2024_dapo_32k"] = [1, 1, 1, 1]
    record = stub_run(tmp_path, seed=1234, scores=both)
    said = json.loads(record.read_text())
    assert said["eval"]["datasets"] == ["math500_100", "aime2024"] and said["eval"]["extra_datasets"] == [
        "aime2024_dapo_32k"
    ]
    assert said["eval"]["scores"]["0"]["aime2024_dapo_32k"]["n"] == 4  # the run scored it
    rc, verdict = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert (rc, verdict["state"], verdict["priority"]) == (4, cv.CALIBRATING, "P2"), verdict
    assert (
        verdict["eval"]["final_accuracy"] == pytest.approx(7 / 12)
        and verdict["registered_as_baseline"] is True
    )
    # the same run as a record of before the names were recorded
    del said["eval"]["datasets"], said["eval"]["extra_datasets"]
    record.write_text(json.dumps(said))
    (tmp_path / "baselines.json").unlink()
    rc, verdict = verdict_of(tmp_path, record, "--role", "baseline", "--register")
    assert (rc, verdict["state"]) == (4, cv.CALIBRATING) and verdict["eval"][
        "final_accuracy"
    ] == pytest.approx(7 / 12)
