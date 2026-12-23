# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The long run's verdict: the rules P1 to P5 at their edges, the bands' store, and the fixed eval sets."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import pytest
import yaml
from rl_e2e import convergence_verdict as cv
from rl_e2e import eval_sets

RECIPE = Path(cv.__file__).with_name("recipes") / "rl_e2e.yaml"
MODEL = "qwen35-35b-a3b"
SETTINGS = {
    "baselines_needed": 3,
    "reward_tail_steps": 20,
    "max_abs_diff": 0.010,
    "max_kl": 0.0005,
    "delta_biz_eval": 0.05,
    "delta_biz_reward": 0.02,
    "severe_factor": 1.5,
    "target_score": 0.45,
}


@pytest.fixture(autouse=True)
def few_draws(monkeypatch):
    monkeypatch.setattr(cv, "BOOTSTRAP_DRAWS", 1000)


def per_problem(correct: int, *, shift: int = 0) -> dict:
    flat = [1] * correct + [0] * (130 - correct)
    flat = flat[-shift:] + flat[:-shift] if shift else flat
    return {"aime2024": flat[:30], "math500_100": flat[30:]}


def run(
    *, correct: int = 65, reward: float = 0.50, early: tuple[int, int] = (40, 55), shift: int = 0, **over
) -> dict:
    """A finished 50-step run as load_run gives it."""
    points = [
        {"steps_trained": s, "accuracy": c / 130, "wall_s": 90.0 * s}
        for s, c in zip((0, 25, 50), (*early, correct))
    ]
    return {
        "run_id": "candidate", "arm": "on", "seed": 9, "aklr_sha": "abc", "steps_wanted": 50, "steps_done": 50, "rc": 0,
        "parse_rc": 0, "abs_diff_mean": 0.0066, "kl_mean": 0.00023, "not_finite_in_run_json": 0, "oom_lines": 0,
        "not_finite_metrics": 0, "reward_by_step": [0.07] * 30 + [reward] * 20, "reward_tail_mean": reward,
        "eval_points": points, "eval_problems_expected": 130,
        "eval_final": {"steps_trained": 50, "accuracy": correct / 130, "problems": 130, "correct": correct,
                       "per_problem": per_problem(correct, shift=shift)},
    } | over  # fmt: skip


def baselines(n: int = 3) -> list[dict]:
    """Eval: mean 0.5, T 0.05, so pass 0.45 and severe 0.425. Reward: mean 0.5, T 0.02, so pass 0.48 and severe 0.47."""
    return [
        run(correct=64 + i, reward=0.49 + 0.01 * i, seed=1234 + 1111 * i, run_id=f"baseline_{i}", arm="off")
        for i in range(n)
    ]


def judged(candidate: dict, base: list[dict] | None = None, **kwargs) -> dict:
    return cv.judge(candidate, baselines() if base is None else base, SETTINGS, **kwargs)


def rule(verdict: dict) -> tuple[str, str]:
    return verdict["priority"], verdict["state"]


# ------------------------------------------------------------------ P1


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"rc": 1}, "exit code 1"),
        ({"parse_rc": 2}, "did not parse"),
        ({"steps_done": 37}, "interrupted: 37 of 50"),
        ({"oom_lines": 2}, "out of memory"),
        ({"not_finite_metrics": 1}, "not a finite number"),
        ({"not_finite_in_run_json": 3}, "not a finite number"),
        ({"abs_diff_mean": 0.010}, "abs_diff 0.01 is at or above the red line 0.01"),
        ({"kl_mean": 0.0005}, "train_rollout_kl 0.0005 is at or above the red line 0.0005"),
        ({"abs_diff_mean": None}, "abs_diff was not measured"),
        ({"eval_final": None}, "the fixed eval has no result"),
        ({"eval_problems_expected": 100}, "130 problems, the fixed set 100"),
        (
            {"eval_final": {**run()["eval_final"], "steps_trained": 25}},
            "after 25 steps, not after the run's 50",
        ),
        ({"reward_tail_mean": None}, "reward of the last steps was not measured"),
    ],
)
@pytest.mark.parametrize("n", [0, 1, 3])
def test_a_hard_red_line_fails_whatever_the_baselines_say(change, said, n):
    verdict = judged(run(correct=70, reward=0.6) | change, baselines(n))
    assert rule(verdict) == ("P1", cv.FAIL)
    assert any(said in why for why in verdict["why"]), verdict["why"]


def test_just_under_the_red_lines_is_not_p1():
    assert rule(judged(run(abs_diff_mean=0.00999, kl_mean=0.000499))) == ("P4", cv.PASS)


# ------------------------------------------------------------------ P2


@pytest.mark.parametrize(
    ("n", "role", "label"),
    [(0, "candidate", "0/3"), (0, "baseline", "1/3"), (1, "baseline", "2/3"), (2, "candidate", "2/3")],
)
def test_without_its_baselines_a_run_is_calibrating_and_a_baseline_counts_itself(n, role, label):
    verdict = judged(run(correct=64), baselines(n), role=role)
    assert rule(verdict) == ("P2", cv.CALIBRATING)
    assert verdict["band"] is None and verdict["baselines"]["label"] == label


def test_a_loss_whose_interval_ends_below_minus_delta_fails_without_a_band():
    verdict = judged(run(correct=45), baselines(1), role="baseline")
    compared = verdict["comparison"]["eval"]
    assert rule(verdict) == ("P2", cv.FAIL)
    assert (compared["lost"], compared["gained"]) == (19, 0) and compared["ci95"][1] < -0.05
    assert verdict["baselines"]["label"] == "1/3", "a baseline that failed is not counted"


def test_a_loss_whose_interval_reaches_minus_delta_stays_calibrating():
    verdict = judged(run(correct=60), baselines(1))
    assert verdict["state"] == cv.CALIBRATING and verdict["comparison"]["eval"]["ci95"][1] >= -0.05


@pytest.mark.parametrize(("seed", "reference"), [(1234, "baseline_0"), (777, "baseline_1")])
def test_the_reference_is_the_baseline_of_the_same_seed_else_the_latest(seed, reference):
    assert judged(run(seed=seed), baselines(2))["comparison"]["reference"] == reference


# ------------------------------------------------------------------ P3, P4, P5


@pytest.mark.parametrize(
    ("correct", "reward", "expected"),
    [
        (65, 0.50, ("P4", cv.PASS)),
        (59, 0.50, ("P4", cv.PASS)),
        (58, 0.50, ("P5", cv.RECHECK)),
        (56, 0.50, ("P5", cv.RECHECK)),
        (55, 0.50, ("P3", cv.FAIL)),
        (65, 0.4801, ("P4", cv.PASS)),
        (65, 0.4799, ("P5", cv.RECHECK)),
        (65, 0.4701, ("P5", cv.RECHECK)),
        (65, 0.4699, ("P3", cv.FAIL)),
        (58, 0.46, ("P3", cv.FAIL)),
        (100, 0.90, ("P4", cv.PASS)),
    ],
)
def test_the_band_gives_pass_recheck_or_fail_at_its_lines(correct, reward, expected):
    assert rule(judged(run(correct=correct, reward=reward))) == expected


@pytest.mark.parametrize(("line", "state"), [("pass_line", cv.PASS), ("severe_line", cv.RECHECK)])
def test_exactly_on_a_line_the_run_is_on_the_better_side(line, state):
    candidate = run()
    candidate["eval_final"]["accuracy"] = judged(run())["band"]["eval"][line]
    assert judged(candidate)["state"] == state


def test_baselines_that_spread_widen_the_band_beyond_delta():
    band = cv.band_of([0.40, 0.50, 0.60], 0.05, 1.5)
    assert band["T"] == pytest.approx(0.2)
    assert (band["pass_line"], band["severe_line"]) == (pytest.approx(0.3), pytest.approx(0.2))


@pytest.mark.parametrize(
    ("correct", "expected"), [(57, ("P5", cv.FAIL)), (64, ("P4", cv.PASS)), (40, ("P3", cv.FAIL))]
)
def test_a_re_run_that_lands_at_the_edge_again_fails(correct, expected):
    assert rule(judged(run(correct=correct, seed=10), recheck_of="first")) == expected


def test_every_run_falls_under_the_first_rule_that_applies():
    seen = set()
    grid = itertools.product((0, 1, 3), (40, 55, 57, 65), (0.4699, 0.475, 0.48), (0, 1), (None, "first"))
    for n, correct, reward, rc, recheck_of in grid:
        verdict = judged(run(correct=correct, reward=reward, rc=rc), baselines(n), recheck_of=recheck_of)
        severe = correct / 130 < 0.425 or reward < 0.47
        passes = correct / 130 >= 0.45 and reward >= 0.48
        expected = "P1" if rc else "P2" if n < 3 else "P3" if severe else "P4" if passes else "P5"
        assert verdict["priority"] == expected
        assert verdict["exit_code"] == cv.EXIT[verdict["state"]]
        seen.add(rule(verdict))
    assert seen == {("P1", cv.FAIL), ("P2", cv.FAIL), ("P2", cv.CALIBRATING), ("P3", cv.FAIL), ("P4", cv.PASS),
                    ("P5", cv.RECHECK), ("P5", cv.FAIL)}  # fmt: skip


# ------------------------------------------------------------------ what is reported beside the state


def test_time_to_target_is_the_first_eval_at_the_target_and_never_the_state():
    reached = judged(run(early=(40, 60), rc=1))
    assert reached["state"] == cv.FAIL
    assert reached["time_to_target"] == {
        "state": cv.REACHED, "target_score": 0.45, "step": 25, "wall_s": 2250.0, "score": 60 / 130,
    }  # fmt: skip
    missed = cv.judge(run(), baselines(), SETTINGS | {"target_score": 0.9})
    assert missed["state"] == cv.PASS
    assert missed["time_to_target"] == {
        "state": cv.NOT_REACHED, "target_score": 0.9, "best_score": 0.5, "best_at_step": 50,
    }  # fmt: skip


def test_mcnemar_is_the_exact_binomial_test_of_the_problems_that_differ():
    assert cv.mcnemar_exact(0, 0) == cv.mcnemar_exact(5, 5) == 1.0
    assert cv.mcnemar_exact(0, 5) == pytest.approx(2 * 0.5**5)
    assert cv.mcnemar_exact(1, 9) == cv.mcnemar_exact(9, 1) == pytest.approx(2 * (1 + 10) / 2**10)


def test_the_bootstrap_interval_is_seeded_and_as_wide_as_the_normal_one():
    diffs = [0.0] * 100 + [-1.0] * 20 + [1.0] * 10
    found = cv.bootstrap_ci(diffs, draws=2000, seed=1)
    assert found == cv.bootstrap_ci(diffs, draws=2000, seed=1)
    sd = math.sqrt(sum((d + 10 / 130) ** 2 for d in diffs) / 130)
    assert found["mean"] == pytest.approx(-10 / 130)
    assert found["hi"] - found["lo"] == pytest.approx(2 * 1.96 * sd / math.sqrt(130), rel=0.15)


def test_runs_are_paired_problem_by_problem_and_only_on_the_same_problems():
    compared = cv.compare_with(run(shift=10), baselines()[1:2], SETTINGS)["eval"]
    assert compared["diff"] == 0 and compared["gained"] == compared["lost"] == 10
    other = run()
    other["eval_final"]["per_problem"] = {"aime2024": [1] * 30, "math500_100": [1] * 99}
    with pytest.raises(cv.InputError, match="same problems"):
        cv.paired(run(), other)


# ------------------------------------------------------------------ reading a run


def score_lines(rollout: int, rewards: dict[str, list]) -> str:
    return "".join(
        json.dumps({"rollout_id": rollout, "dataset": name, "index": i, "reward": r, "truncated": False,
                    "at": "2026-12-20T10:00:00Z"}) + "\n"
        for name, values in rewards.items() for i, r in enumerate(values)
    )  # fmt: skip


def test_an_eval_under_rollout_k_is_after_k_plus_one_steps_but_for_the_one_before_training(tmp_path):
    path = tmp_path / "scores.jsonl"
    path.write_text(
        score_lines(0, {"a": [0, 1], "b": [1, 1, 0]})
        + score_lines(0, {"a": [1, 1], "b": [1, 1, 0]})
        + score_lines(49, {"a": [1, 1], "b": [1, 1, None]})
    )
    points = cv.read_scores(path)
    assert [(p["steps_trained"], p["correct"], p["no_reward"]) for p in points] == [
        (0, 3, 0),
        (1, 4, 0),
        (50, 4, 1),
    ]
    assert points[0]["per_problem"] == {"a": [0, 1], "b": [1, 1, 0]}


@pytest.mark.parametrize(
    ("line", "counts"),
    [
        ("torch.OutOfMemoryError: HIP out of memory. Tried to allocate", True),
        ("step 3: {'train/loss': nan, 'train/grad_norm': 0.1}", False),
        ("step 3: {'rollout/raw_reward': np.float64(-inf)}", False),
    ],
)
def test_the_log_scan_counts_out_of_memory_and_metrics_that_are_not_finite(line, counts):
    found = cv.scan_log(f"step 1: {{'train/loss': 0.5}}\n{line}\n")
    assert (found["oom_lines"] > 0, found["not_finite_metrics"] > 0) == (counts, not counts)


STEP = {
    "step_time_s": 90.0,
    "abs_diff": 0.0066,
    "train_rollout_kl": 0.00023,
    "grad_norm": 0.07,
    "raw_reward": 0.5,
}


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda rows: rows[-1].update(dict.fromkeys(STEP, None), raw_reward=0.5), "interrupted: 11 of 12"),
        (
            lambda rows: rows[5].update(grad_norm=None),
            "step 5 has no complete training record (missing grad_norm)",
        ),
        (lambda rows: rows.pop(7), "steps [7] are not in the log"),
        (lambda rows: rows.append(dict(rows[3])), "steps [3] are logged twice"),
        (lambda rows: rows[4].update(abs_diff=float("nan")), "not a finite number"),
    ],
)
def test_a_step_counts_only_with_its_one_complete_training_record(change, said):
    rows = [{"step": n, **STEP} for n in range(12)]
    change(rows)
    record = {
        "steps_wanted": 12,
        "rc": 0,
        "parse_rc": 0,
        "log_scan": {"oom_lines": 0, "not_finite_metrics": 0},
    }
    loaded = cv.load_run(record, run_json={"per_step": rows}, points=[], tail_steps=20)
    assert any(said in why for why in cv.red_lines(loaded, SETTINGS))


# ------------------------------------------------------------------ one run from its files, and the store


@pytest.fixture
def judge(tmp_path):
    """Judge a 12-step run of 12 problems, `right` of them right, from the files that come back from a node."""
    recipe = yaml.safe_load(RECIPE.read_text())["models"][MODEL]
    config = tmp_path / "recipe.yaml"
    config.write_text(yaml.safe_dump({"models": {MODEL: {"convergence": recipe["convergence"]}}}))
    store = tmp_path / "convergence" / "baselines.json"

    def call(seed: int, right: int = 7, arm: str = "off", previous: dict | None = None, **changes) -> dict:
        out = tmp_path / f"run_{seed}"
        (out / "l4").mkdir(parents=True, exist_ok=True)
        (out / "scores.jsonl").write_text(score_lines(11, {"math500_100": [1] * right + [0] * (12 - right)}))
        steps = [{"step": n, **STEP} for n in range(12)]
        health = {"abs_diff_mean": 0.0066, "train_rollout_kl_mean": 0.00023}
        (out / "l4" / "run.json").write_text(json.dumps({"per_step": steps, "health_metrics": health}))
        record = {
            "run_id": f"r{seed}", "seed": seed, "arm": arm, "aklr_sha": None, "model_id": MODEL, "steps_wanted": 12,
            "rc": 0, "parse_rc": 0, "image_digest": "sha256:a", "aiter_mode": "stack", "aiter_sha": "1",
            "eval": {"sha256": "e", "problems": 12, "scores_file": "/node/out/scores.jsonl"},
            "run_json": "/node/out/l4/run.json", "log_scan": {"oom_lines": 0, "not_finite_metrics": 0},
            "inputs": {name: "x" for name in cv.BAND_INPUTS},
        } | changes  # fmt: skip
        (out / "l4" / "convergence_run.json").write_text(json.dumps(record))
        role = "baseline" if arm == "off" else "candidate"
        return cv.judge_record(out / "l4" / "convergence_run.json", config=config, baselines=store, role=role,
                               register_run=role == "baseline", previous=previous)  # fmt: skip

    call.store = store
    return call


def test_three_baselines_make_the_band_a_candidate_is_held_to(judge):
    assert [judge(seed)["baselines"]["label"] for seed in (1, 2, 3)] == ["1/3", "2/3", "3/3"]
    (band,) = json.loads(judge.store.read_text())["bands"].values()
    assert [r["seed"] for r in band["runs"]] == [1, 2, 3]
    held = judge(4, arm="on")
    assert rule(held) == ("P4", cv.PASS) and held["registered_as_baseline"] is False
    assert held["band"]["eval"]["mean"] == pytest.approx(7 / 12)
    assert rule(judge(5, right=1, arm="on")) == ("P3", cv.FAIL)


def test_a_baseline_that_failed_is_not_registered(judge):
    verdict = judge(1, log_scan={"oom_lines": 1, "not_finite_metrics": 0})
    assert rule(verdict) == ("P1", cv.FAIL) and verdict["registered_as_baseline"] is False
    assert not judge.store.exists()


@pytest.mark.parametrize("run_id", ["r1", "another"])
def test_a_band_takes_one_baseline_a_seed(judge, run_id):
    judge(1)
    with pytest.raises(cv.InputError, match="already"):
        judge(1, run_id=run_id)


@pytest.mark.parametrize(
    "change",
    [
        {"image_digest": "sha256:b"},
        {"aiter_sha": "2"},
        {"eval": {"sha256": "other"}},
        {"steps_wanted": 100},
        *({"inputs": {**dict.fromkeys(cv.BAND_INPUTS, "x"), name: "y"}} for name in cv.BAND_INPUTS),
    ],
)
def test_a_run_made_of_anything_else_is_of_another_band(change):
    record = {"image_digest": "sha256:a", "aiter_sha": "1", "steps_wanted": 50, "eval": {"sha256": "e"},
              "inputs": dict.fromkeys(cv.BAND_INPUTS, "x")}  # fmt: skip
    assert cv.band_id(cv.band_key(record | change, "r")) != cv.band_id(cv.band_key(record, "r"))


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"inputs": {}}, "does not say its model_weights_rev"),
        ({"log_scan": None}, "P1 cannot be judged"),
        ({"log_scan": {"oom_lines": None}}, "P1 cannot be judged"),
    ],
)
def test_a_record_that_does_not_say_what_the_verdict_needs_is_refused(judge, change, said):
    with pytest.raises(cv.InputError, match=said):
        judge(1, **change)
    assert not judge.store.exists()


@pytest.mark.parametrize(
    ("change", "band", "said"),
    [
        ({"run_id": "first"}, "b1", "this same run"),
        ({"seed": 9}, "b1", "this run's seed 9"),
        ({"aklr_sha": "other"}, "b1", "another candidate"),
        ({"arm": "off"}, "b1", "another candidate"),
        ({}, "b2", "band b1, this run against b2"),
    ],
)
def test_a_recheck_is_another_seed_of_the_same_candidate_and_band(change, band, said):
    asked = judged(run(correct=57, run_id="first"))
    asked["baselines"]["band"] = "b1"
    again = run(run_id="second", seed=10)
    assert cv.recheck_problems(asked, again, "b1") == []
    assert any(said in problem for problem in cv.recheck_problems(asked, again | change, band))


def test_only_a_verdict_that_asked_for_a_recheck_is_rechecked(judge):
    calibrating = judge(1)
    with pytest.raises(cv.InputError, match="not NEEDS_RECHECK"):
        judge(2, previous=calibrating)


# ------------------------------------------------------------------ the fixed eval sets


@pytest.fixture
def sources(tmp_path):
    """Made-up sources, and the manifest of two problems of the one and the whole of the other."""
    math500, aime = tmp_path / "test.jsonl", tmp_path / "aime.jsonl"
    math500.write_text(
        "".join(
            json.dumps({"unique_id": f"p{i}", "problem": f"{i}?", "answer": str(i)}) + "\n" for i in range(5)
        )
    )
    aime.write_text('{"prompt": "x", "label": "1"}\n')
    wanted = "\n".join(eval_sets.math500_lines(eval_sets.read_jsonl(math500), ["p3", "p1"])) + "\n"
    sets = [
        {"name": "math500_100", "file": "math500_100.jsonl", "problems": 2, "ids": ["p3", "p1"],
         "sha256": hashlib.sha256(wanted.encode()).hexdigest(), "source": {"sha256": eval_sets.sha256_file(math500)}},
        {"name": "aime2024", "file": "aime-2024.jsonl", "problems": 1, "sha256": eval_sets.sha256_file(aime)},
    ]  # fmt: skip
    manifest = {"schema": eval_sets.MANIFEST_SCHEMA, "sets": sets, "sha256": eval_sets.set_digest(sets)}
    return manifest, math500, aime


def test_the_eval_sets_are_built_in_the_manifests_order_and_a_changed_file_is_told(sources, tmp_path):
    manifest, math500, aime = sources
    out = tmp_path / "out"
    eval_sets.build(manifest, math500, aime, out)
    assert [row["label"] for row in eval_sets.read_jsonl(out / "math500_100.jsonl")] == ["3", "1"]
    (out / "math500_100.jsonl").write_text('{"label": "3"}\n')
    (out / "aime-2024.jsonl").unlink()
    first, second = eval_sets.check(manifest, out)
    assert "math500_100.jsonl: sha256" in first and "aime-2024.jsonl is not in" in second


def test_eval_sets_are_not_built_from_another_source_or_without_one(sources, tmp_path):
    manifest, math500, aime = sources
    with pytest.raises(ValueError, match="--aime is needed"):
        eval_sets.build(manifest, math500, None, tmp_path / "out")
    math500.write_text(math500.read_text() + "\n")
    with pytest.raises(ValueError, match="not the MATH-500 file"):
        eval_sets.build(manifest, math500, aime, tmp_path / "out")


@pytest.mark.parametrize("path", sorted(RECIPE.with_name("eval_sets").glob("*.json")), ids=lambda p: p.stem)
def test_a_committed_manifest_holds_its_own_digest(path):
    manifest = json.loads(path.read_text())
    assert eval_sets.set_digest(manifest["sets"]) == manifest["sha256"]
    assert manifest["problems"] == sum(s["problems"] for s in manifest["sets"])
