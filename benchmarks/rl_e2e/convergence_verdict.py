#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""L4, the weekly / pre-release convergence verdict: one long run (50-100 steps, Fully-Async 4+4) with a fixed eval
every N steps, held to the golden AKLR-off baselines of the same image and recipe.

    convergence_verdict.py judge --record <convergence_run.json> --baselines results/convergence/baselines.json \\
        [--role baseline --register] [--recheck-of <verdict.json>] --out-json <verdict.json>
    convergence_verdict.py status --baselines results/convergence/baselines.json

What is compared. The fixed eval (rl_e2e/eval_sets.py: 100 problems of MATH-500 and the 30 of AIME 2024, greedy,
one sample a problem) gives every problem a 0 or a 1 at each eval; a run's eval score is the fraction right at
its last eval. Its reward is the mean raw reward of its last `reward_tail_steps` (20) training steps.

The state is the first of five rules that applies; they exclude each other, and every run falls under one:

    P1  a hard red line: the run did not finish its steps, ended non-zero, ran out of memory, logged a metric
        that is not finite, has no complete final eval, or its mean abs_diff / train_rollout_kl is at or above
        the line (0.010 / 0.0005)                                                             -> FAIL
    P2  fewer than `baselines_needed` (3) golden baselines: no band can be drawn yet. With a baseline to
        compare with (the one of the same seed, else the latest), the paired difference of the two runs'
        final evals, problem by problem, is bootstrapped: a 95% interval whose upper end is below -delta_biz
        is a loss that needs no band                                                          -> FAIL
        anything else                                                                         -> BASELINE_CALIBRATING
    P3  with the band (mean and sd of the baselines; T = max(2 sd, delta_biz), each for eval and reward): eval
        below mean - 1.5 T, or reward below its mean - 1.5 T                                  -> FAIL (no re-run)
    P4  eval at or above mean - T and reward at or above its mean - T                         -> PASS
    P5  what is left: within the band's edge on one side, short of severe. The first time     -> NEEDS_RECHECK
        (re-run once with another seed, --recheck-of this verdict); a re-run that lands here  -> FAIL

Reported beside the state, and never part of it: Time-to-Target-Score, the first eval whose score is at or above
the recipe's `target_score` (its step and the wall time to it), or TARGET_NOT_REACHED; the McNemar test of the
paired final evals; the run's reward against a baseline's step by step.

A golden baseline is an AKLR-off run judged with --role baseline: P1 holds it like any run, P2 compares it with
the baselines already there, and --register adds it to its band when it did not fail. A band is one model, image,
AITER, recipe, eval set and step count: a new image or recipe starts a new band at 0 of 3.

Exit: 0 PASS, 1 FAIL, 3 NEEDS_RECHECK, 4 BASELINE_CALIBRATING, 2 the inputs do not read. Standard library only
(PyYAML for the recipe).
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

# benchmarks/rl_e2e: recipes/, gates/, runners/, profilers/ and site/ are under it
REPO = Path(__file__).resolve().parent
VERDICT_VERSION = 1
STORE_SCHEMA = "rl_convergence_baselines/1"
PASS, FAIL, CALIBRATING, RECHECK = "PASS", "FAIL", "BASELINE_CALIBRATING", "NEEDS_RECHECK"
EXIT = {PASS: 0, FAIL: 1, RECHECK: 3, CALIBRATING: 4}
REACHED, NOT_REACHED = "REACHED", "TARGET_NOT_REACHED"
DEFAULTS = {
    "baselines_needed": 3,
    "reward_tail_steps": 20,
    "max_abs_diff": 0.010,
    "max_kl": 0.0005,
    "delta_biz_eval": 0.05,
    "delta_biz_reward": 0.02,
    "severe_factor": 1.5,
    "target_score": None,
    "bootstrap_draws": 10000,
    "bootstrap_seed": 20261220,
}


# what a train step's record must hold for the step to count as done
STEP_FIELDS = ("step_time_s", "abs_diff", "train_rollout_kl", "grad_norm", "raw_reward")


class InputError(ValueError):
    pass


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------ statistics


def bootstrap_ci(diffs: list[float], *, draws: int, seed: int, level: float = 0.95) -> dict:
    """The percentile bootstrap interval of the mean of paired differences (candidate minus reference, one a
    problem). The draws are seeded: the same two runs give the same interval."""
    n = len(diffs)
    if n == 0:
        raise InputError("no paired problem to bootstrap")
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    lo = means[max(int(math.floor((1 - level) / 2 * draws)), 0)]
    hi = means[min(int(math.ceil((1 + level) / 2 * draws)) - 1, draws - 1)]
    return {"mean": sum(diffs) / n, "lo": lo, "hi": hi, "n": n, "draws": draws, "level": level}


def mcnemar_exact(gained: int, lost: int) -> float:
    """The exact (binomial) two-sided McNemar p-value of `gained` problems the candidate alone got right against
    `lost` the reference alone got right. 1.0 when no problem differs."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def band_of(values: list[float], delta: float, severe: float) -> dict:
    """The band a run is held to: the baselines' mean and sample sd, T = max(2 sd, delta), and the two lines."""
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    t = max(2 * sd, delta)
    return {"mean": mean, "sd": sd, "n": len(values), "delta_biz": delta, "T": t, "T_severe": severe * t,
            "pass_line": mean - t, "severe_line": mean - severe * t, "values": values}  # fmt: skip


# ------------------------------------------------------------------ reading a run


def fixed_datasets(record: dict, config_path: str | Path | None = None) -> list[str] | None:
    """The datasets of the fixed eval a run is judged on: the names its record states (`eval.datasets`), else those of
    the manifest the recipe names (`convergence.eval.sets`). A run's eval may carry further sets (the recipe's
    `eval.extra_datasets`: AIME 2024 in another wording, at another response limit); they are scored into the same
    file and are no part of what a band compares. None: neither says, and every row is taken."""
    stated = (record.get("eval") or {}).get("datasets")
    if stated:
        return list(stated)
    try:
        import yaml

        recipe = yaml.safe_load(Path(config_path).read_text())["models"][record["model_id"]]["convergence"]
        manifest = json.loads((REPO / recipe["eval"]["sets"]).read_text())
        return [entry["name"] for entry in manifest["sets"]]
    except (OSError, KeyError, TypeError, ValueError):
        return None


def read_scores(path: str | Path, datasets: list[str] | None = None) -> list[dict]:
    """The eval points of a score file (runners/eval_scores_hook.py), in the order they were run: each
    {steps_trained, rollout_id, per_problem: {dataset: [0/1 by problem]}, no_reward, at}. With `datasets`
    (fixed_datasets), the rows of any other dataset are left out: an extra eval set is not the fixed eval's.

    Miles logs the eval before training under rollout id 0 and the eval after step k under rollout id k - 1: the
    first pass under id 0 is the weights as shipped (0 steps), any other pass is id + 1 steps."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if datasets is not None:
        rows = [row for row in rows if row["dataset"] in set(datasets)]
    points: list[dict] = []
    seen: dict[int, set] = {}
    current: dict[int, dict] = {}
    passes: dict[int, int] = {}
    for row in rows:
        rid, key = int(row["rollout_id"]), (row["dataset"], int(row["index"]))
        if rid not in current or key in seen[rid]:
            passes[rid] = passes.get(rid, -1) + 1
            seen[rid] = set()
            current[rid] = {"rollout_id": rid, "steps_trained": 0 if rid == 0 and passes[rid] == 0 else rid + 1,
                            "samples": {}, "no_reward": 0, "truncated": 0, "at": row.get("at")}  # fmt: skip
            points.append(current[rid])
        seen[rid].add(key)
        point = current[rid]
        point["samples"].setdefault(row["dataset"], {}).setdefault(
            int(row.get("problem", row["index"])), []
        ).append(row["reward"])
        point["no_reward"] += row["reward"] is None
        point["truncated"] += bool(row.get("truncated"))
        point["at"] = row.get("at") or point["at"]
    for point in points:
        # a problem is right when its sample is (with several samples a problem: when most of them are)
        point["per_problem"] = {
            dataset: [int(sum(bool(r) for r in problems[i]) * 2 > len(problems[i])) for i in sorted(problems)]
            for dataset, problems in sorted(point.pop("samples").items())
        }
        flat = [v for values in point["per_problem"].values() for v in values]
        point.update(problems=len(flat), correct=sum(flat), accuracy=sum(flat) / len(flat) if flat else None,
                     by_dataset={d: {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v) if v else None}
                                 for d, v in point["per_problem"].items()})  # fmt: skip
    return points


def scan_log(text: str) -> dict:
    """What a run's log says of the red lines a run JSON does not carry: out of memory, a metric that is not finite."""
    import re

    oom = len(re.findall(r"CUDA out of memory|HIP out of memory|OutOfMemoryError|out of memory", text))
    nan = len(
        re.findall(
            r"'(?:train|rollout|perf)/[^']+': (?:[A-Za-z_][\w.]*\()*['\"]?[-+]?(?:nan|inf)",
            text,
            flags=re.IGNORECASE,
        )
    )
    return {"oom_lines": oom, "not_finite_metrics": nan}


def load_run(
    record: dict,
    *,
    run_json: dict | None,
    points: list[dict],
    log_text: str | None,
    settings: dict,
    log_scan: dict | None = None,
) -> dict:
    """A run as the verdict reads it, from what rl_e2e/run_track_b.py convergence left."""
    logged = sorted((run_json or {}).get("per_step", []), key=lambda r: r["step"])
    # a step is done when it trained: its time and its training metrics are there. The parser makes a row as soon
    # as a step's rollout is logged, so a run that was cut in a step has a row for it and no training in it
    steps, incomplete, numbers = [], [], [row["step"] for row in logged]
    for row in logged:
        missing = [key for key in STEP_FIELDS if row.get(key) is None]
        (incomplete if missing else steps).append(
            row if not missing else {"step": row["step"], "missing": missing}
        )
    repeated = sorted({n for n in numbers if numbers.count(n) > 1})
    gaps = sorted(set(range(max(numbers) + 1)) - set(numbers)) if numbers else []
    tail = int(settings["reward_tail_steps"])
    rewards = [row.get("raw_reward") for row in steps]

    def finite(values):
        return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]

    health = (run_json or {}).get("health_metrics", {})
    not_finite = sum(1 for row in steps for key in ("abs_diff", "train_rollout_kl", "grad_norm", "raw_reward")
                     if isinstance(row.get(key), float) and not math.isfinite(row[key]))  # fmt: skip
    # the record's own scan, made of the whole log where the run was (a log that came back from a node is its
    # tail); else this log
    scan = log_scan or (
        scan_log(log_text) if log_text is not None else {"oom_lines": None, "not_finite_metrics": None}
    )
    start = (record.get("window") or {}).get("start_epoch")
    for point in points:
        try:
            stamp = (
                calendar.timegm(time.strptime(point["at"], "%Y-%m-%dT%H:%M:%SZ")) if point.get("at") else None
            )
        except ValueError:
            stamp = None
        point["wall_s"] = round(stamp - start, 1) if stamp is not None and start else None
    final = points[-1] if points else None
    return {
        "run_id": record.get("run_id"),
        "arm": record.get("arm"),
        "seed": record.get("seed"),
        "aklr_sha": record.get("aklr_sha"),
        "steps_wanted": record.get("steps_wanted"),
        "steps_done": len(steps),
        "steps_logged": len(logged),
        "steps_incomplete": incomplete,
        "steps_repeated": repeated,
        "steps_missing": gaps,
        "rc": record.get("rc"),
        "parse_rc": record.get("parse_rc"),
        "abs_diff_mean": health.get("abs_diff_mean"),
        "abs_diff_max": max(finite(row.get("abs_diff") for row in steps), default=None),
        "kl_mean": health.get("train_rollout_kl_mean"),
        "kl_max": max(finite(row.get("train_rollout_kl") for row in steps), default=None),
        "not_finite_in_run_json": not_finite,
        **scan,
        "reward_by_step": rewards,
        "reward_tail_steps": tail,
        # the mean of the last steps there are; none when one of them has no finite reward
        "reward_tail_mean": statistics.fmean(rewards[-tail:]) if rewards and len(finite(rewards[-tail:])) == len(rewards[-tail:]) else None,
        "eval_points": [{k: p[k] for k in ("steps_trained", "rollout_id", "problems", "correct", "accuracy", "by_dataset",
                                           "no_reward", "truncated", "at", "wall_s")} for p in points],
        "eval_final": None if final is None else {"steps_trained": final["steps_trained"], "accuracy": final["accuracy"],
                                                  "problems": final["problems"], "correct": final["correct"],
                                                  "per_problem": final["per_problem"]},
        "eval_sets_sha256": (record.get("eval") or {}).get("sha256"),
        "eval_problems_expected": (record.get("eval") or {}).get("problems"),
        "step_time_mean_s": ((run_json or {}).get("step_time_breakdown") or {}).get("global_step_time_mean_s"),
        "wall_s": record.get("wall_s"),
        "node": record.get("node"),
    }  # fmt: skip


# ------------------------------------------------------------------ the state machine


def red_lines(run: dict, settings: dict) -> list[str]:
    """P1: every hard red line the run crossed (empty: none)."""
    crossed = []
    if run.get("rc") not in (0, None):
        crossed.append(f"the run ended with exit code {run['rc']}")
    if run.get("parse_rc") not in (0, None):
        crossed.append(f"the run's log did not parse (exit code {run['parse_rc']})")
    wanted, done = run.get("steps_wanted"), run.get("steps_done")
    if wanted is None or done is None or done < wanted:
        crossed.append(f"interrupted: {done} of {wanted} steps")
    for row in run.get("steps_incomplete") or ():
        crossed.append(
            f"step {row['step']} has no complete training record (missing {', '.join(row['missing'])})"
        )
    if run.get("steps_repeated"):
        crossed.append(f"steps {run['steps_repeated']} are logged twice")
    if run.get("steps_missing"):
        crossed.append(f"steps {run['steps_missing']} are not in the log")
    if run.get("oom_lines"):
        crossed.append(f"out of memory ({run['oom_lines']} line(s) of the log)")
    if run.get("not_finite_in_run_json") or run.get("not_finite_metrics"):
        crossed.append("a metric that is not a finite number (NaN or infinite)")
    for name, value, limit in (("abs_diff", run.get("abs_diff_mean"), settings["max_abs_diff"]),
                               ("train_rollout_kl", run.get("kl_mean"), settings["max_kl"])):  # fmt: skip
        if value is None or not math.isfinite(value):
            crossed.append(f"{name} was not measured")
        elif value >= limit:
            crossed.append(f"{name} {value:.6g} is at or above the red line {limit:g}")
    final = run.get("eval_final")
    expected = run.get("eval_problems_expected")
    if final is None or final.get("accuracy") is None:
        crossed.append("the fixed eval has no result")
    else:
        if expected is not None and final["problems"] != expected:
            crossed.append(f"the final eval has {final['problems']} problems, the fixed set {expected}")
        if wanted is not None and final["steps_trained"] != wanted:
            crossed.append(
                f"the last eval is after {final['steps_trained']} steps, not after the run's {wanted}"
            )
    if run.get("reward_tail_mean") is None:
        crossed.append("the reward of the last steps was not measured")
    return crossed


def paired(candidate: dict, reference: dict) -> list[int]:
    """Candidate minus reference at the final eval, one difference a problem, sets and order as the fixed eval's."""
    ours, theirs = candidate["eval_final"]["per_problem"], reference["eval_final"]["per_problem"]
    if sorted(ours) != sorted(theirs) or any(len(ours[d]) != len(theirs[d]) for d in ours):
        raise InputError("the two runs were not evaluated on the same problems")
    return [a - b for dataset in sorted(ours) for a, b in zip(ours[dataset], theirs[dataset])]


def compare_with(candidate: dict, reference: dict, settings: dict) -> dict:
    """The candidate against one baseline, problem by problem at the final eval, and step by step in reward."""
    diffs = paired(candidate, reference)
    gained, lost = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    ci = bootstrap_ci(
        [float(d) for d in diffs],
        draws=int(settings["bootstrap_draws"]),
        seed=int(settings["bootstrap_seed"]),
    )
    tail = int(settings["reward_tail_steps"])
    ours, theirs = candidate["reward_by_step"][-tail:], reference["reward_by_step"][-tail:]
    step_diffs = [a - b for a, b in zip(ours, theirs) if a is not None and b is not None]
    return {
        "reference": reference["run_id"],
        "reference_seed": reference.get("seed"),
        "same_seed": reference.get("seed") == candidate.get("seed"),
        "eval": {"candidate": candidate["eval_final"]["accuracy"], "reference": reference["eval_final"]["accuracy"],
                 "problems": len(diffs), "gained": gained, "lost": lost, "same": len(diffs) - gained - lost,
                 "diff": ci["mean"], "ci95": [ci["lo"], ci["hi"]], "bootstrap_draws": ci["draws"],
                 "mcnemar_p": mcnemar_exact(gained, lost)},
        # the reward of the same step in the two runs: a difference of the seeds too, unless they are the same
        "reward": {"candidate_tail_mean": candidate["reward_tail_mean"], "reference_tail_mean": reference["reward_tail_mean"],
                   "tail_steps": len(step_diffs), "mean_step_diff": statistics.fmean(step_diffs) if step_diffs else None,
                   "steps_below_reference": sum(d < 0 for d in step_diffs),
                   "alarm": bool(step_diffs) and statistics.fmean(step_diffs) < -settings["delta_biz_reward"]},
    }  # fmt: skip


def time_to_target(run: dict, target: float | None) -> dict:
    """The first eval at or above the target score: reported, never part of the state."""
    points = [p for p in run.get("eval_points", ()) if p.get("accuracy") is not None]
    if target is None:
        return {"state": "NO_TARGET", "target_score": None}
    best = max(points, key=lambda p: p["accuracy"], default=None)
    for point in sorted(points, key=lambda p: p["steps_trained"]):
        if point["accuracy"] >= target:
            return {"state": REACHED, "target_score": target, "step": point["steps_trained"], "wall_s": point.get("wall_s"),
                    "score": point["accuracy"]}  # fmt: skip
    return {"state": NOT_REACHED, "target_score": target,
            "best_score": best["accuracy"] if best else None, "best_at_step": best["steps_trained"] if best else None}  # fmt: skip


def judge(run: dict, baselines: list[dict], settings: dict | None = None, *, role: str = "candidate",
          is_recheck: bool = False, recheck_of: str | None = None) -> dict:  # fmt: skip
    """The L4 verdict of one run against the golden baselines of its band: exactly one of the four states, and
    the rule (P1 to P5) that gave it."""
    settings = {**DEFAULTS, **(settings or {})}
    needed = int(settings["baselines_needed"])
    n = len(baselines)
    verdict: dict = {
        "gate": "L4_convergence",
        "verdict_version": VERDICT_VERSION,
        "run_id": run.get("run_id"),
        "role": role,
        "arm": run.get("arm"),
        "seed": run.get("seed"),
        "aklr_sha": run.get("aklr_sha"),
        "baselines": {"n": n, "needed": needed, "runs": [b["run_id"] for b in baselines],
                      "seeds": [b.get("seed") for b in baselines]},
        "recheck": {"is_recheck": is_recheck, "of": recheck_of},
        "settings": {k: settings[k] for k in sorted(DEFAULTS)},
        "eval": {"final_accuracy": (run.get("eval_final") or {}).get("accuracy"),
                 "final_step": (run.get("eval_final") or {}).get("steps_trained"),
                 "points": run.get("eval_points", [])},
        "reward": {"tail_mean": run.get("reward_tail_mean"), "tail_steps": run.get("reward_tail_steps"),
                   "by_step": [None if v is None else round(v, 4) for v in run.get("reward_by_step", ())]},
        "health": {k: run.get(k) for k in ("abs_diff_mean", "abs_diff_max", "kl_mean", "kl_max", "steps_done",
                                           "steps_wanted", "rc", "oom_lines", "not_finite_metrics")},
        "time_to_target": time_to_target(run, settings.get("target_score")),
        "comparison": None,
        "band": None,
    }  # fmt: skip

    def done(state: str, priority: str, why: list[str]) -> dict:
        calibrated = n + (1 if role == "baseline" and state != FAIL else 0)
        verdict.update(state=state, priority=priority, why=why, exit_code=EXIT[state],
                       **{"pass": state == PASS})  # fmt: skip
        # how many golden baselines the band has once this run is counted (a baseline that did not fail is one)
        verdict["baselines"]["label"] = f"{min(calibrated, needed)}/{needed}"
        return verdict

    crossed = red_lines(run, settings)
    if crossed:
        return done(FAIL, "P1", crossed)

    if n < needed:
        if not baselines:
            return done(
                CALIBRATING,
                "P2",
                [f"no golden baseline yet: nothing to compare with ({needed} are needed for a band)"],
            )
        same_seed = [b for b in baselines if b.get("seed") == run.get("seed")]
        reference = (same_seed or baselines)[-1]
        verdict["comparison"] = compared = compare_with(run, reference, settings)
        upper, delta = compared["eval"]["ci95"][1], settings["delta_biz_eval"]
        if upper < -delta:
            return done(FAIL, "P2", [f"{n} of {needed} baselines: the paired eval difference against {reference['run_id']} is "
                                     f"{compared['eval']['diff']:+.4f} with a 95% interval ending at {upper:+.4f}, below "
                                     f"-{delta:g}"])  # fmt: skip
        return done(CALIBRATING, "P2", [f"{n} of {needed} baselines: no band yet; the paired eval difference against "
                                        f"{reference['run_id']} is {compared['eval']['diff']:+.4f}, 95% interval "
                                        f"[{compared['eval']['ci95'][0]:+.4f}, {upper:+.4f}], not below -{delta:g}"])  # fmt: skip

    severe = float(settings["severe_factor"])
    eval_band = band_of([b["eval_final"]["accuracy"] for b in baselines], settings["delta_biz_eval"], severe)
    reward_band = band_of([b["reward_tail_mean"] for b in baselines], settings["delta_biz_reward"], severe)
    score, reward = run["eval_final"]["accuracy"], run["reward_tail_mean"]
    verdict["band"] = {"eval": {**eval_band, "value": score}, "reward": {**reward_band, "value": reward}}
    same_seed = [b for b in baselines if b.get("seed") == run.get("seed")]
    verdict["comparison"] = compare_with(run, (same_seed or baselines)[-1], settings)
    severe_hits = [f"{name} {value:.4f} is below {band['severe_line']:.4f} (mean {band['mean']:.4f} - {severe:g} x T {band['T']:.4f})"
                   for name, value, band in (("eval", score, eval_band), ("reward", reward, reward_band))
                   if value < band["severe_line"]]  # fmt: skip
    if severe_hits:
        return done(FAIL, "P3", severe_hits)
    if score >= eval_band["pass_line"] and reward >= reward_band["pass_line"]:
        return done(PASS, "P4", [f"eval {score:.4f} >= {eval_band['pass_line']:.4f} and reward {reward:.4f} >= "
                                 f"{reward_band['pass_line']:.4f} (mean - T of {n} baselines)"])  # fmt: skip
    edge = [f"{name} {value:.4f} is between {band['severe_line']:.4f} and {band['pass_line']:.4f}"
            for name, value, band in (("eval", score, eval_band), ("reward", reward, reward_band))
            if value < band["pass_line"]]  # fmt: skip
    if is_recheck:
        return done(
            FAIL,
            "P5",
            [*edge, f"this is the re-run of {recheck_of or 'a NEEDS_RECHECK'}: still at the band's edge"],
        )
    return done(RECHECK, "P5", [*edge, "re-run once with another seed (--recheck-of this verdict)"])


# ------------------------------------------------------------------ the baselines' store


def band_key(record: dict, settings: dict) -> dict:
    """What a band is of: a baseline of another image, AITER, recipe, eval set or length belongs to another band."""
    return {
        "model_id": record.get("model_id"),
        "image_digest": record.get("image_digest"),
        "aiter_mode": record.get("aiter_mode"),
        "aiter_sha": record.get("aiter_sha"),
        "steps": record.get("steps_wanted"),
        "eval_sets_sha256": (record.get("eval") or {}).get("sha256"),
        "eval_settings": (record.get("eval") or {}).get("settings"),
        "recipe_sha256": settings.get("recipe_sha256"),
        # what the run trained on and with, by content (the run's own record: run_track_b.py run_inputs)
        **{name: (record.get("inputs") or {}).get(name) for name in BAND_INPUTS},
    }


BAND_INPUTS = (
    "model_weights_rev",
    "dataset_sha256",
    "miles_recipe_sha256",
    "rollout_shuffle",
    "rollout_seed",
)


def band_problems(key: dict) -> list[str]:
    """Why a run cannot be put in a band: an input of it is not on record (a band of unknown inputs would take any run)."""
    return [
        f"the run's record does not say its {name}"
        for name in ("image_digest", *BAND_INPUTS)
        if key.get(name) is None
    ]


def band_id(key: dict) -> str:
    return sha256_json(key)[:16]


def load_store(path: str | Path | None) -> dict:
    if path and Path(path).is_file() and Path(path).read_text().strip():
        store = json.loads(Path(path).read_text())
        if store.get("schema") != STORE_SCHEMA:
            raise InputError(f"{path}: not a {STORE_SCHEMA} store")
        return store
    return {"schema": STORE_SCHEMA, "bands": {}}


def baseline_entry(run: dict, verdict: dict, file: str | None) -> dict:
    """What a band keeps of a golden baseline: enough to pair a later run with it problem by problem."""
    return {
        "run_id": run["run_id"], "seed": run.get("seed"), "arm": run.get("arm"), "node": run.get("node"),
        "steps": run.get("steps_done"), "file": file, "registered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "state_when_registered": verdict["state"], "eval_final": run["eval_final"], "eval_points": run["eval_points"],
        "reward_by_step": run["reward_by_step"], "reward_tail_mean": run["reward_tail_mean"],
        "abs_diff_mean": run.get("abs_diff_mean"), "kl_mean": run.get("kl_mean"),
        "step_time_mean_s": run.get("step_time_mean_s"), "wall_s": run.get("wall_s"),
    }  # fmt: skip


def register(store: dict, key: dict, entry: dict, needed: int) -> dict:
    band = store["bands"].setdefault(band_id(key), {"key": key, "needed": needed, "runs": []})
    if entry["run_id"] in {r["run_id"] for r in band["runs"]}:
        raise InputError(f"{entry['run_id']} is already a baseline of band {band_id(key)}")
    if entry.get("seed") in {r.get("seed") for r in band["runs"]}:
        raise InputError(
            f"band {band_id(key)} already has a baseline of seed {entry.get('seed')}: each is of its own seed"
        )
    band["runs"].append(entry)
    return band


def recheck_problems(previous: dict, run: dict, band: str) -> list[str]:
    """Why a run is not the one re-run a NEEDS_RECHECK verdict asked for (empty: it is): the verdict asked for one,
    of the same candidate (arm and AKLR commit) against the same band; this is another run, of another seed."""
    problems = []
    if previous.get("state") != RECHECK:
        problems.append(f"its state is {previous.get('state')}, not {RECHECK}")
    if (previous.get("baselines") or {}).get("band") != band:
        problems.append(
            f"it was judged against band {(previous.get('baselines') or {}).get('band')}, this run against {band}"
        )
    if previous.get("arm") != run.get("arm") or previous.get("aklr_sha") != run.get("aklr_sha"):
        problems.append("it is of another candidate (arm or AKLR commit)")
    if previous.get("run_id") == run.get("run_id"):
        problems.append("it is this same run: a re-run is another run")
    if previous.get("seed") == run.get("seed"):
        problems.append(f"it has this run's seed {run.get('seed')}: the re-run takes another seed")
    return problems


def recipe_settings(config_path: Path, model_id: str) -> dict:
    """The verdict's settings as recipes/rl_e2e.yaml gives them for a model."""
    import yaml

    config = yaml.safe_load(Path(config_path).read_text())
    recipe = config["models"][model_id]["convergence"]
    lines, delta = recipe.get("red_lines") or {}, recipe.get("delta_biz") or {}
    picked = {
        "baselines_needed": recipe.get("baselines_needed"), "reward_tail_steps": recipe.get("reward_tail_steps"),
        "max_abs_diff": lines.get("abs_diff"), "max_kl": lines.get("train_rollout_kl"),
        "delta_biz_eval": delta.get("eval"), "delta_biz_reward": delta.get("reward"),
        "severe_factor": recipe.get("severe_factor"), "target_score": recipe.get("target_score"),
    }  # fmt: skip
    settings = {k: v for k, v in picked.items() if v is not None}
    # the band is of the recipe that was run: what the run does, not what the verdict is told to tolerate
    # (the Miles recipe file is in the band by its content, from the run's own record: band_key)
    settings["recipe_sha256"] = sha256_json({k: recipe.get(k) for k in ("steps", "skip_first", "eval")})
    return settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("judge", help="the verdict of one long run")
    sub.add_argument(
        "--record", required=True, help="convergence_run.json of rl_e2e/run_track_b.py convergence"
    )
    sub.add_argument("--run-json", help="the run JSON (default: the record's)")
    sub.add_argument("--scores", help="the eval score file (default: the record's)")
    sub.add_argument(
        "--log", help="the run's log, scanned for out-of-memory and non-finite lines (default: the record's)"
    )
    sub.add_argument("--config", type=Path, default=REPO / "recipes" / "rl_e2e.yaml")
    sub.add_argument("--baselines", help="the golden baselines' store (results/convergence/baselines.json)")
    sub.add_argument("--role", choices=("candidate", "baseline"), default="candidate")
    sub.add_argument(
        "--register",
        action="store_true",
        help="with --role baseline: add the run to its band unless it failed",
    )
    sub.add_argument("--recheck-of", help="the NEEDS_RECHECK verdict this run is the re-run of")
    sub.add_argument("--target-score", type=float, help="default: the recipe's")
    sub.add_argument("--out-json", required=True)
    sub = commands.add_parser("status", help="the bands of a store: how many baselines each has")
    sub.add_argument("--baselines", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            store = load_store(args.baselines)
            print(json.dumps({bid: {"baselines": f"{len(b['runs'])}/{b['needed']}", "runs": [r["run_id"] for r in b["runs"]],
                                    "model": b["key"].get("model_id"), "steps": b["key"].get("steps")}
                              for bid, b in store["bands"].items()}, indent=2))  # fmt: skip
            return 0
        record = json.loads(Path(args.record).read_text())
        base = Path(args.record).resolve().parent

        def located(explicit: str | None, recorded: str | None) -> Path | None:
            """A file the record names: where it says, else beside the record (a result fetched from a node)."""
            if explicit:
                return Path(explicit)
            if not recorded:
                return None
            path = Path(recorded)
            return (
                path
                if path.is_file()
                else next((p for p in (base / path.name, base.parent / path.name) if p.is_file()), path)
            )

        run_path, scores_path = (
            located(args.run_json, record.get("run_json")),
            located(args.scores, (record.get("eval") or {}).get("scores_file")),
        )
        log_path = located(args.log, record.get("log"))
        settings = recipe_settings(args.config, record["model_id"])
        if args.target_score is not None:
            settings["target_score"] = args.target_score
        run_json = json.loads(run_path.read_text()) if run_path and run_path.is_file() else None
        points = (
            read_scores(scores_path, fixed_datasets(record, args.config))
            if scores_path and scores_path.is_file()
            else []
        )
        log_text = log_path.read_text(errors="replace") if log_path and log_path.is_file() else None
        log_scan = record.get("log_scan")
        if log_scan is not None and not all(
            isinstance(log_scan.get(name), int) for name in ("oom_lines", "not_finite_metrics")
        ):
            raise InputError(
                "the record's log_scan does not read: oom_lines and not_finite_metrics as counts"
            )
        if log_scan is None and log_text is None:
            # P1 holds a run to its log (out of memory, a metric that is not finite): without it nothing is judged
            raise InputError(
                "the record carries no log_scan and the run's log is not there: P1 cannot be judged"
            )
        run = load_run(
            record,
            run_json=run_json,
            points=points,
            log_text=log_text,
            settings={**DEFAULTS, **settings},
            log_scan=log_scan,
        )
        store = load_store(args.baselines)
        key = band_key(record, settings)
        band = store["bands"].get(band_id(key), {"runs": []})
        baselines = [b for b in band["runs"] if b["run_id"] != run["run_id"]]
        previous = json.loads(Path(args.recheck_of).read_text()) if args.recheck_of else None
        if previous is not None:
            wrong = recheck_problems(previous, run, band_id(key))
            if wrong:
                raise InputError(f"--recheck-of {args.recheck_of}: " + "; ".join(wrong))
        missing = band_problems(key)
        if missing and (args.register or band.get("runs")):
            raise InputError("; ".join(missing))
        verdict = judge(run, baselines, settings, role=args.role, is_recheck=previous is not None,
                        recheck_of=(previous or {}).get("run_id"))  # fmt: skip
        verdict["baselines"]["band"] = band_id(key)
        verdict["baselines"]["band_key"] = key
        registered = False
        if args.register:
            if args.role != "baseline":
                raise InputError("--register goes with --role baseline")
            if record.get("arm") != "off":
                raise InputError("a golden baseline is an AKLR-off run")
            if verdict["state"] != FAIL:
                if not args.baselines:
                    raise InputError("--register needs --baselines")
                register(
                    store,
                    key,
                    baseline_entry(run, verdict, Path(args.out_json).name),
                    int({**DEFAULTS, **settings}["baselines_needed"]),
                )
                Path(args.baselines).parent.mkdir(parents=True, exist_ok=True)
                Path(args.baselines).write_text(json.dumps(store, indent=1, sort_keys=True) + "\n")
                registered = True
        verdict["registered_as_baseline"] = registered
    except (InputError, OSError, ValueError, KeyError) as error:
        print(f"convergence_verdict: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"gate": "L4", "state": verdict["state"], "priority": verdict["priority"],
                      "baselines": verdict["baselines"]["label"], "why": verdict["why"][:3],
                      "eval": verdict["eval"]["final_accuracy"], "reward_tail": verdict["reward"]["tail_mean"],
                      "time_to_target": verdict["time_to_target"]["state"], "registered": registered}))  # fmt: skip
    return verdict["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
