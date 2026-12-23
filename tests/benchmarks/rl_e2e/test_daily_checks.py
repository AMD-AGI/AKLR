# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/daily_checks.py and the single-set eval manifest: what the daily 25-step pair is held to beside its speed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"
from rl_e2e import eval_sets
from rl_e2e.gates import daily_checks

V1 = REPO / "recipes" / "eval_sets" / "fixed_eval_v1.json"
V2 = REPO / "recipes" / "eval_sets" / "fixed_eval_math500_v2.json"


# ------------------------------------------------------------------ the eval manifests


def test_the_daily_manifest_is_math500_alone_and_the_same_file_as_v1():
    v1, v2 = json.loads(V1.read_text()), json.loads(V2.read_text())
    assert [s["name"] for s in v2["sets"]] == ["math500_100"] and v2["problems"] == 100
    assert v2["sets"][0] == v1["sets"][0]  # the same problems, the same built file, the same digest of it
    assert v2["sha256"] == eval_sets.set_digest(v2["sets"]) != v1["sha256"]
    assert v2["derived_from"] == {"name": "fixed_eval_v1", "sha256": v1["sha256"]}
    # the baseline's manifest still reads: two sets, 130 problems
    assert [s["name"] for s in v1["sets"]] == ["math500_100", "aime2024"] and v1["problems"] == 130


def test_derive_is_what_wrote_the_committed_manifest():
    derived = eval_sets.derive(json.loads(V1.read_text()), ["math500_100"], "fixed_eval_math500_v2")
    assert derived == json.loads(V2.read_text())
    with pytest.raises(ValueError, match="has no set"):
        eval_sets.derive(json.loads(V1.read_text()), ["gsm8k"], "x")
    with pytest.raises(ValueError, match="has no set"):
        eval_sets.derive(json.loads(V1.read_text()), [], "x")


def _sources(tmp_path: Path, n: int = 120) -> tuple[Path, Path]:
    math500 = tmp_path / "test.jsonl"
    math500.write_text("".join(json.dumps({"unique_id": f"test/algebra/{i}.json", "problem": f"What is {i} + 1?",
                                           "answer": str(i + 1)}) + "\n" for i in range(n)))  # fmt: skip
    aime = tmp_path / "aime-2024.jsonl"
    aime.write_text("".join(json.dumps({"prompt": f"aime {i}", "label": str(i)}) + "\n" for i in range(30)))
    return math500, aime


def test_select_and_build_with_and_without_aime(tmp_path):
    math500, aime = _sources(tmp_path)
    single = eval_sets.select(math500, None)
    both = eval_sets.select(math500, aime)
    assert single["name"] == "fixed_eval_math500_v2" and [s["name"] for s in single["sets"]] == [
        "math500_100"
    ]
    assert both["name"] == "fixed_eval_v1" and both["problems"] == 130
    assert single["sets"][0] == both["sets"][0]
    # a single-set manifest builds without the AIME file, and one directory serves both manifests
    built = eval_sets.build(single, math500, None, tmp_path / "out")
    assert [b["name"] for b in built] == ["math500_100"] and eval_sets.check(single, tmp_path / "out") == []
    assert any("aime-2024.jsonl is not in" in p for p in eval_sets.check(both, tmp_path / "out"))
    with pytest.raises(ValueError, match="--aime is needed"):
        eval_sets.build(both, math500, None, tmp_path / "out2")
    eval_sets.build(both, math500, aime, tmp_path / "out")
    assert eval_sets.check(both, tmp_path / "out") == [] and eval_sets.check(single, tmp_path / "out") == []


def test_command_line_select_derive_build_check(tmp_path, capsys):
    math500, aime = _sources(tmp_path)
    v1, v2 = tmp_path / "v1.json", tmp_path / "v2.json"
    assert eval_sets.main(["select", "--math500", str(math500), "--aime", str(aime), "--out", str(v1)]) == 0
    assert (
        eval_sets.main(
            ["derive", "--from", str(v1), "--set", "math500_100", "--name", "daily", "--out", str(v2)]
        )
        == 0
    )
    assert json.loads(v2.read_text())["name"] == "daily"
    assert (
        eval_sets.main(
            ["build", "--manifest", str(v2), "--math500", str(math500), "--out", str(tmp_path / "d")]
        )
        == 0
    )
    assert eval_sets.main(["check", "--manifest", str(v2), "--dir", str(tmp_path / "d")]) == 0
    assert eval_sets.main(["check", "--manifest", str(v1), "--dir", str(tmp_path / "d")]) == 1
    capsys.readouterr()


# ------------------------------------------------------------------ the weight-update check


CMD = "CMD: python3 train_async.py --check-weight-update-equal --check-weight-update-skip-list visual\n"
COMPARE = "(CommandActor pid=7) [2026-12-22 10:00:00 PID9] [WeightChecker] handle action=compare allow_quant_error=False\n"


def compares(engines: int) -> str:
    """One comparison by each of `engines` engines, each its own Ray actor and process, as a run's log holds them."""
    return "".join(
        COMPARE.replace("pid=7", f"pid={70 + e}").replace("PID9", f"PID{90 + e}") for e in range(engines)
    )


def test_weight_update_equal_needs_the_request_a_compare_and_no_unequal_tensor():
    ok = daily_checks.weight_update_equal(CMD + compares(4), engines=4)
    assert ok == {"pass": True, "requested": True, "compares": 4, "engines": 4, "engines_compared": 4,
                  "unequal_tensors": 0, "unequal_lines": []}  # fmt: skip
    # four lines of ONE engine say nothing of the other three; nor do three engines of four
    same = daily_checks.weight_update_equal(CMD + COMPARE * 4, engines=4)
    assert not same["pass"] and (same["compares"], same["engines_compared"]) == (4, 1)
    assert not daily_checks.weight_update_equal(CMD + compares(3), engines=4)["pass"]
    # lines that name no process cannot show which engines compared
    bare = "[WeightChecker] handle action=compare allow_quant_error=False\n"
    assert not daily_checks.weight_update_equal(CMD + bare * 4, engines=4)["pass"]
    assert daily_checks.weight_update_equal(CMD + bare)["pass"]  # one engine, as a pruned smoke's
    assert not daily_checks.weight_update_equal(COMPARE * 4)["pass"]  # never asked for
    assert not daily_checks.weight_update_equal(CMD)["pass"]  # asked for, never compared
    bad = daily_checks.weight_update_equal(
        CMD + COMPARE + "AssertionError: check tensor equality failed: model.layers.3.mlp\n"
    )
    assert not bad["pass"] and bad["unequal_tensors"] == 1 and "model.layers.3.mlp" in bad["unequal_lines"][0]
    # Miles's own dump of its arguments counts as the request, coloured or not
    dump = "\x1b[36m(pid=1)\x1b[0m   check_weight_update_equal ......... True\n" + COMPARE
    assert daily_checks.weight_update_equal(dump)["pass"]
    assert not daily_checks.weight_update_equal("  check_weight_update_equal ......... False\n" + COMPARE)[
        "requested"
    ]


# ------------------------------------------------------------------ when the evals ran


def _eval_log(pairs: list[tuple[str, str, int]]) -> str:
    lines = []
    for start, end, rollout in pairs:
        lines.append(f"(RolloutExecutor pid=1) [{start}.817 rollout_executor] fully_async_rollout.py:136 - Pausing "
                     "fully-async producer submissions for shared-engine eval\n")  # fmt: skip
        lines.append("Eval math500_100:  50%|#####     | 50/100 [00:30<00:30,  1.6it/s]\n")
        lines.append(f"(RolloutExecutor pid=1) [{end}.249 rollout_executor] metrics.py:58 - eval {rollout}: "
                     "{'eval/math500_100': 0.91}\n")  # fmt: skip
    return "".join(lines)


def test_eval_timing_and_the_steps_an_eval_delays():
    log = _eval_log(
        [
            ("2026-12-21 08:44:08", "2026-12-21 08:45:37", 0),
            ("2026-12-21 09:27:01", "2026-12-21 09:28:45", 24),
        ]
    )
    evals = daily_checks.eval_timing(log)
    assert [(e["rollout_id"], e["wall_s"]) for e in evals] == [(0, 89.0), (24, 104.0)]
    # in a 50-step run the eval after step 24 delays step 25, the one before training delays step 1
    assert daily_checks.delayed_steps(evals, 50) == [1, 25]
    # the daily pair: one eval, after the last of 25 steps: no step is delayed
    assert daily_checks.delayed_steps(evals[1:], 25) == []
    assert daily_checks.eval_timing("no eval here\n") == []


# ------------------------------------------------------------------ the eval after the last step


def _scores(
    path: Path,
    rewards: list[int],
    *,
    rollout_id: int = 24,
    dataset: str = "math500_100",
    earlier: bool = False,
) -> Path:
    rows = []
    if earlier:  # an eval before training, logged under rollout id 0
        rows += [
            {"rollout_id": 0, "dataset": dataset, "index": i, "problem": i, "reward": 0, "truncated": False}
            for i in range(len(rewards))
        ]
    rows += [{"rollout_id": rollout_id, "dataset": dataset, "index": i, "problem": i, "reward": r, "truncated": False,
              "at": "2026-12-22T10:00:00Z"} for i, r in enumerate(rewards)]  # fmt: skip
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_final_eval_within_tolerance_better_and_worse(tmp_path):
    off = _scores(tmp_path / "off.jsonl", [1] * 90 + [0] * 10)
    same = daily_checks.final_eval(
        {"off": off, "on": _scores(tmp_path / "on.jsonl", [1] * 88 + [0] * 12)}, steps=25
    )
    assert same["pass"] and same["state"] == daily_checks.EQUIVALENT
    assert same["paired"] | {"ci95": None} == {
        "problems": 100,
        "both_right": 88,
        "on_only": 0,
        "off_only": 2,
        "neither": 10,
        "diff": -0.02,
        "ci95": None,
        "bootstrap_draws": 10000,
        "mcnemar_p": 0.5,
    }
    assert same["arms"]["on"]["correct"] == 88 and same["arms"]["off"]["steps_trained"] == 25
    assert len(same["per_problem"]["on"]) == 100
    worse = daily_checks.final_eval(
        {"off": off, "on": _scores(tmp_path / "w.jsonl", [1] * 70 + [0] * 30)}, steps=25
    )
    assert not worse["pass"] and worse["state"] == daily_checks.WORSE and worse["paired"]["ci95"][1] < 0
    better = daily_checks.final_eval(
        {"off": _scores(tmp_path / "o2.jsonl", [1] * 70 + [0] * 30), "on": off}, steps=25
    )
    assert better["pass"] and better["state"] == daily_checks.BETTER
    # a drop the tolerance covers is not a failure even where its interval excludes zero
    small = daily_checks.final_eval(
        {"off": off, "on": _scores(tmp_path / "s.jsonl", [1] * 86 + [0] * 14)}, steps=25, delta=0.05
    )
    assert small["pass"] and small["paired"]["diff"] == -0.04
    # the same two files give the same interval: the bootstrap is seeded
    again = daily_checks.final_eval(
        {"off": off, "on": _scores(tmp_path / "on.jsonl", [1] * 88 + [0] * 12)}, steps=25
    )
    assert again["paired"] == same["paired"]


def test_final_eval_is_not_run_without_both_arms_last_step_eval(tmp_path):
    off = _scores(tmp_path / "off.jsonl", [1] * 100)
    missing = daily_checks.final_eval({"off": off, "on": tmp_path / "absent.jsonl"}, steps=25)
    assert not missing["pass"] and missing["state"] == daily_checks.NOT_RUN and "AKLR-on" in missing["why"]
    early = daily_checks.final_eval(
        {"off": off, "on": _scores(tmp_path / "on.jsonl", [1] * 100, rollout_id=11)}, steps=25
    )
    assert not early["pass"] and "after 12 steps" in early["why"]
    fewer = daily_checks.final_eval({"off": off, "on": _scores(tmp_path / "f.jsonl", [1] * 99)}, steps=25)
    assert not fewer["pass"] and "same problems" in fewer["why"]
    # an eval before training in the file does not stand in for the last one, and does not hide it
    both = daily_checks.final_eval(
        {"off": _scores(tmp_path / "o3.jsonl", [1] * 100, earlier=True), "on": off}, steps=25
    )
    assert (
        both["pass"] and both["arms"]["off"]["evals_in_file"] == 2 and both["arms"]["off"]["correct"] == 100
    )


def test_final_eval_reads_one_dataset_of_a_two_set_file(tmp_path):
    rows = [{"rollout_id": 24, "dataset": d, "index": i, "problem": i, "reward": int(d == "math500_100"), "truncated": d != "math500_100"}
            for d, n in (("math500_100", 100), ("aime2024", 30)) for i in range(n)]  # fmt: skip
    path = tmp_path / "two.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    only = daily_checks.final_eval({"off": path, "on": path}, steps=25, dataset="math500_100")
    assert only["arms"]["on"]["problems"] == 100 and only["arms"]["on"]["accuracy"] == 1.0
    everything = daily_checks.final_eval({"off": path, "on": path}, steps=25)
    assert everything["arms"]["on"]["problems"] == 130


# ------------------------------------------------------------------ the last steps' window


def _run(rewards: list[float], kl_loss: float = 0.0009) -> dict:
    return {
        "per_step": [
            {"step": i, "raw_reward": r, "kl_loss": kl_loss + (i % 3) * 1e-5, "loss": 1e-7}
            for i, r in enumerate(rewards)
        ]
    }


def test_tail_window_compares_window_means_never_step_against_step():
    base = [0.05 * (i // 5) + (0.03 if i % 2 else -0.03) for i in range(25)]
    # the same curve, its steps' noise in the opposite phase: every step differs, the window does not
    other = [0.05 * (i // 5) + (-0.03 if i % 2 else 0.03) for i in range(25)]
    held = daily_checks.tail_window({"off": _run(base), "on": _run(other)}, steps=25)
    assert held["pass"] and held["steps"] == [15, 24] and held["metrics"]["reward"]["status"] == "PASS"
    assert abs(held["metrics"]["reward"]["diff"]) < 1e-9
    assert [row["steps"] for row in held["curve"]] == [[0, 4], [5, 9], [10, 14], [15, 19], [20, 24]]
    assert held["metrics"]["loss"]["limits"] == "reported"


def test_tail_window_fails_a_reward_that_is_lower_beyond_tolerance_and_noise():
    base = [0.3 + (0.02 if i % 2 else -0.02) for i in range(25)]
    lower = daily_checks.tail_window({"off": _run(base), "on": _run([r - 0.10 for r in base])}, steps=25)
    assert not lower["pass"] and lower["failed"] == ["reward"]
    # lower by less than the tolerance: holds
    close = daily_checks.tail_window({"off": _run(base), "on": _run([r - 0.03 for r in base])}, steps=25)
    assert close["pass"]
    # a noisy pair: the tolerance widens to two standard errors of the difference
    noisy_off = [0.3 + (0.2 if i % 2 else -0.2) for i in range(25)]
    noisy = daily_checks.tail_window(
        {"off": _run(noisy_off), "on": _run([r - 0.08 for r in noisy_off])}, steps=25
    )
    assert noisy["pass"] and noisy["metrics"]["reward"]["tolerance"] > 0.08
    # higher reward never fails
    assert daily_checks.tail_window({"off": _run(base), "on": _run([r + 0.2 for r in base])}, steps=25)[
        "pass"
    ]


def test_tail_window_kl_loss_and_missing_metrics():
    base = [0.3] * 25
    drift = daily_checks.tail_window({"off": _run(base, 0.0009), "on": _run(base, 0.0030)}, steps=25)
    assert not drift["pass"] and drift["failed"] == ["kl_loss"]
    assert daily_checks.tail_window({"off": _run(base, 0.0009), "on": _run(base, 0.0011)}, steps=25)["pass"]
    # a run JSON of before the loss was exported: the reward alone is judged
    bare = {"per_step": [{"step": i, "raw_reward": 0.3} for i in range(25)]}
    old = daily_checks.tail_window({"off": bare, "on": bare}, steps=25)
    assert old["pass"] and old["metrics"]["kl_loss"]["status"] == "NOT_LOGGED"
    # no reward in the window of an arm: nothing to hold the pair to
    cut = {"per_step": [{"step": i, "raw_reward": 0.3} for i in range(12)]}
    short = daily_checks.tail_window({"off": bare, "on": cut}, steps=25)
    assert not short["pass"] and short["metrics"]["reward"]["status"] == "NOT_LOGGED"
