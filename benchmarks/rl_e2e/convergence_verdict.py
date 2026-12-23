# SPDX-License-Identifier: MIT
"""The verdict of a long run (L4) against the golden AKLR-off baselines of its band.

    python3 -m rl_e2e verdict judge --record <convergence_run.json> --config <recipe> --baselines <store> \\
        --role candidate|baseline [--recheck-of <verdict.json>] --out-json <verdict.json>

A run's eval score is the fraction of the fixed eval's problems right at its last eval; its reward is the mean raw
reward of its last `reward_tail_steps` steps. The first rule that applies gives the state:

    P1  a hard red line: not all steps done, a non-zero exit, out of memory, a metric that is not finite, no
        complete final eval, or a mean abs_diff / train_rollout_kl at or above its line      -> FAIL
    P2  fewer than `baselines_needed` baselines, so no band. Paired problem by problem with one baseline (the same
        seed's, else the latest), the 95% bootstrap interval ends below -delta_biz           -> FAIL
        anything else                                                                        -> BASELINE_CALIBRATING
    P3  eval or reward below its severe line, mean - severe_factor * T, T = max(2 sd, delta_biz)   -> FAIL
    P4  eval and reward both at or above their pass line, mean - T                           -> PASS
    P5  what is left, the band's edge: the first time (re-run once with another seed)        -> NEEDS_RECHECK
        a re-run that lands here again                                                       -> FAIL

Time-to-Target-Score and the comparison with one baseline are reported and never decide a state above P2.
A band is one model, image, AITER, recipe, eval set, data and step count; its baselines are AKLR-off runs that did
not fail, one a seed. The thresholds are the recipe's (`convergence` in recipes/rl_e2e.yaml).

Exit: 0 PASS, 1 FAIL, 2 the inputs do not read, 3 NEEDS_RECHECK, 4 BASELINE_CALIBRATING.
"""

from __future__ import annotations

import argparse
import calendar
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

from utils.files import read_json, sha256_json, utc_now, write_json

STORE_SCHEMA = "rl_convergence_baselines/1"
PASS, FAIL, CALIBRATING, RECHECK = "PASS", "FAIL", "BASELINE_CALIBRATING", "NEEDS_RECHECK"
EXIT = {PASS: 0, FAIL: 1, RECHECK: 3, CALIBRATING: 4}
REACHED, NOT_REACHED = "REACHED", "TARGET_NOT_REACHED"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261220
# What a train step's record must hold for the step to count as done.
STEP_FIELDS = ("step_time_s", "abs_diff", "train_rollout_kl", "grad_norm", "raw_reward")
BAND_INPUTS = (
    "model_weights_rev",
    "dataset_sha256",
    "miles_recipe_sha256",
    "rollout_shuffle",
    "rollout_seed",
)


class InputError(ValueError):
    pass


# ------------------------------------------------------------------ statistics


def bootstrap_ci(diffs: list[float], *, draws: int, seed: int, level: float = 0.95) -> dict:
    """The percentile bootstrap interval of the mean of paired differences, one a problem."""
    n = len(diffs)
    if n == 0:
        raise InputError("no paired problem to bootstrap")
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    lo = means[max(int(math.floor((1 - level) / 2 * draws)), 0)]
    hi = means[min(int(math.ceil((1 + level) / 2 * draws)) - 1, draws - 1)]
    return {"mean": sum(diffs) / n, "lo": lo, "hi": hi, "n": n, "draws": draws, "level": level}


def mcnemar_exact(gained: int, lost: int) -> float:
    """The exact two-sided McNemar p-value of the problems only one of the two runs got right."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)


def band_of(values: list[float], delta: float, severe: float) -> dict:
    """The band's two lines from the baselines' mean and sample sd."""
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    t = max(2 * sd, delta)
    return {"mean": mean, "sd": sd, "n": len(values), "delta_biz": delta, "T": t, "T_severe": severe * t,
            "pass_line": mean - t, "severe_line": mean - severe * t, "values": values}  # fmt: skip


# ------------------------------------------------------------------ reading a run


def read_scores(path: str | Path) -> list[dict]:
    """The eval points of a score file (runners/eval_scores_hook.py), in the order they were run.

    Miles logs the eval before training under rollout id 0, and the eval after step k under id k - 1: the first
    pass under id 0 is 0 steps, any other pass is id + 1."""
    points: list[dict] = []
    current: dict[int, dict] = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        rollout, dataset, index = int(row["rollout_id"]), row["dataset"], int(row["index"])
        point = current.get(rollout)
        if point is None or index in point["samples"].get(dataset, {}):
            steps = 0 if rollout == 0 and point is None else rollout + 1
            point = current[rollout] = {"rollout_id": rollout, "steps_trained": steps, "samples": {},
                                        "no_reward": 0, "truncated": 0}  # fmt: skip
            points.append(point)
        point["samples"].setdefault(dataset, {})[index] = int(bool(row["reward"]))
        point["no_reward"] += row["reward"] is None
        point["truncated"] += bool(row.get("truncated"))
        point["at"] = row.get("at")
    for point in points:
        samples = point.pop("samples")
        per_problem = {name: [right[i] for i in sorted(right)] for name, right in sorted(samples.items())}
        flat = [v for values in per_problem.values() for v in values]
        point.update(
            per_problem=per_problem,
            problems=len(flat),
            correct=sum(flat),
            accuracy=sum(flat) / len(flat),
            by_dataset={
                name: {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v)}
                for name, v in per_problem.items()
            },
        )
    return points


def scan_log(text: str) -> dict:
    """The red lines only a run's log shows: out of memory, a metric that is not finite."""
    oom = re.findall(r"CUDA out of memory|HIP out of memory|OutOfMemoryError|out of memory", text)
    not_finite = re.findall(
        r"'(?:train|rollout|perf)/[^']+': (?:[A-Za-z_][\w.]*\()*['\"]?[-+]?(?:nan|inf)",
        text,
        flags=re.IGNORECASE,
    )
    return {"oom_lines": len(oom), "not_finite_metrics": len(not_finite)}


def is_finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def load_run(record: dict, *, run_json: dict | None, points: list[dict], tail_steps: int) -> dict:
    """A run as the rules read it, from what `run_track_b.py convergence` left."""
    run_json = run_json or {}
    logged = sorted(run_json.get("per_step", []), key=lambda r: r["step"])
    numbers = [row["step"] for row in logged]
    # The parser makes a row as soon as a step's rollout is logged: a step the run was cut in has one, untrained.
    missing = {row["step"]: [key for key in STEP_FIELDS if row.get(key) is None] for row in logged}
    steps = [row for row in logged if not missing[row["step"]]]
    rewards = [row["raw_reward"] for row in steps]
    tail = rewards[-tail_steps:]
    health = run_json.get("health_metrics", {})
    start = (record.get("window") or {}).get("start_epoch")
    for point in points:
        at = point.get("at") and calendar.timegm(time.strptime(point["at"], "%Y-%m-%dT%H:%M:%SZ"))
        point["wall_s"] = round(at - start, 1) if at and start else None
    evaluated = record.get("eval") or {}

    def highest(name: str):
        return max((row[name] for row in steps if is_finite(row[name])), default=None)

    return {
        **{k: record.get(k) for k in ("run_id", "arm", "seed", "aklr_sha", "steps_wanted", "rc", "parse_rc", "wall_s", "node")},
        **record["log_scan"],
        "steps_done": len(steps),
        "steps_incomplete": [{"step": step, "missing": names} for step, names in missing.items() if names],
        "steps_repeated": sorted({n for n in numbers if numbers.count(n) > 1}),
        "steps_missing": sorted(set(range(max(numbers) + 1)) - set(numbers)) if numbers else [],
        "abs_diff_mean": health.get("abs_diff_mean"),
        "abs_diff_max": highest("abs_diff"),
        "kl_mean": health.get("train_rollout_kl_mean"),
        "kl_max": highest("train_rollout_kl"),
        "not_finite_in_run_json": sum(not is_finite(row[key]) for row in steps for key in STEP_FIELDS),
        "reward_by_step": rewards,
        "reward_tail_mean": statistics.fmean(tail) if tail and all(map(is_finite, tail)) else None,
        "eval_points": [{k: v for k, v in point.items() if k != "per_problem"} for point in points],
        "eval_final": {k: points[-1][k] for k in ("steps_trained", "accuracy", "problems", "correct", "per_problem")}
        if points else None,
        "eval_problems_expected": evaluated.get("problems"),
        "step_time_mean_s": (run_json.get("step_time_breakdown") or {}).get("global_step_time_mean_s"),
    }  # fmt: skip


# ------------------------------------------------------------------ the rules


def red_lines(run: dict, settings: dict) -> list[str]:
    """P1: every hard red line the run crossed (empty: none)."""
    crossed = []
    if run["rc"] != 0:
        crossed.append(f"the run ended with exit code {run['rc']}")
    if run["parse_rc"] != 0:
        crossed.append(f"the run's log did not parse (exit code {run['parse_rc']})")
    wanted, done = run["steps_wanted"], run["steps_done"]
    if done < wanted:
        crossed.append(f"interrupted: {done} of {wanted} steps")
    for row in run.get("steps_incomplete") or ():
        crossed.append(
            f"step {row['step']} has no complete training record (missing {', '.join(row['missing'])})"
        )
    if run.get("steps_repeated"):
        crossed.append(f"steps {run['steps_repeated']} are logged twice")
    if run.get("steps_missing"):
        crossed.append(f"steps {run['steps_missing']} are not in the log")
    if run["oom_lines"]:
        crossed.append(f"out of memory ({run['oom_lines']} line(s) of the log)")
    if run["not_finite_in_run_json"] or run["not_finite_metrics"]:
        crossed.append("a metric that is not a finite number (NaN or infinite)")
    for name, value, limit in (
        ("abs_diff", run["abs_diff_mean"], settings["max_abs_diff"]),
        ("train_rollout_kl", run["kl_mean"], settings["max_kl"]),
    ):
        if not is_finite(value):
            crossed.append(f"{name} was not measured")
        elif value >= limit:
            crossed.append(f"{name} {value:.6g} is at or above the red line {limit:g}")
    final, expected = run["eval_final"], run["eval_problems_expected"]
    if final is None:
        crossed.append("the fixed eval has no result")
    else:
        if final["problems"] != expected:
            crossed.append(f"the final eval has {final['problems']} problems, the fixed set {expected}")
        if final["steps_trained"] != wanted:
            crossed.append(
                f"the last eval is after {final['steps_trained']} steps, not after the run's {wanted}"
            )
    if run["reward_tail_mean"] is None:
        crossed.append("the reward of the last steps was not measured")
    return crossed


def paired(candidate: dict, reference: dict) -> list[int]:
    """Candidate minus reference at the final eval, one difference a problem."""
    ours, theirs = candidate["eval_final"]["per_problem"], reference["eval_final"]["per_problem"]
    if sorted(ours) != sorted(theirs) or any(len(ours[d]) != len(theirs[d]) for d in ours):
        raise InputError("the two runs were not evaluated on the same problems")
    return [a - b for dataset in sorted(ours) for a, b in zip(ours[dataset], theirs[dataset])]


def compare_with(candidate: dict, baselines: list[dict], settings: dict) -> dict:
    """The candidate against one baseline, the same seed's else the latest: problem by problem at the final eval,
    step by step in reward."""
    same_seed = [b for b in baselines if b.get("seed") == candidate.get("seed")]
    reference = (same_seed or baselines)[-1]
    diffs = paired(candidate, reference)
    gained, lost = diffs.count(1), diffs.count(-1)
    ci = bootstrap_ci(diffs, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    tail = settings["reward_tail_steps"]
    steps = [a - b for a, b in zip(candidate["reward_by_step"][-tail:], reference["reward_by_step"][-tail:])]
    mean_step = statistics.fmean(steps)
    return {
        "reference": reference["run_id"],
        "reference_seed": reference.get("seed"),
        "same_seed": bool(same_seed),
        "eval": {"candidate": candidate["eval_final"]["accuracy"], "reference": reference["eval_final"]["accuracy"],
                 "problems": len(diffs), "gained": gained, "lost": lost, "same": len(diffs) - gained - lost,
                 "diff": ci["mean"], "ci95": [ci["lo"], ci["hi"]], "bootstrap_draws": ci["draws"],
                 "mcnemar_p": mcnemar_exact(gained, lost)},
        "reward": {"candidate_tail_mean": candidate["reward_tail_mean"], "reference_tail_mean": reference["reward_tail_mean"],
                   "tail_steps": len(steps), "mean_step_diff": mean_step, "steps_below_reference": sum(d < 0 for d in steps),
                   "alarm": mean_step < -settings["delta_biz_reward"]},
    }  # fmt: skip


def time_to_target(run: dict, target: float | None) -> dict:
    """The first eval at or above the target score."""
    points = sorted(run["eval_points"], key=lambda p: p["steps_trained"])
    if target is None:
        return {"state": "NO_TARGET", "target_score": None}
    for point in points:
        if point["accuracy"] >= target:
            return {"state": REACHED, "target_score": target, "step": point["steps_trained"], "wall_s": point["wall_s"],
                    "score": point["accuracy"]}  # fmt: skip
    best = max(points, key=lambda p: p["accuracy"], default={})
    return {"state": NOT_REACHED, "target_score": target,
            "best_score": best.get("accuracy"), "best_at_step": best.get("steps_trained")}  # fmt: skip


def judge(run: dict, baselines: list[dict], settings: dict, *, role: str = "candidate",
          recheck_of: str | None = None) -> dict:  # fmt: skip
    """The verdict of one run against the baselines of its band. `recheck_of` names the run this one re-runs."""
    needed, n = settings["baselines_needed"], len(baselines)
    final = run["eval_final"] or {}
    verdict: dict = {
        "gate": "L4_convergence",
        "run_id": run.get("run_id"),
        "role": role,
        "arm": run.get("arm"),
        "seed": run.get("seed"),
        "aklr_sha": run.get("aklr_sha"),
        "baselines": {"n": n, "needed": needed, "runs": [b["run_id"] for b in baselines],
                      "seeds": [b.get("seed") for b in baselines]},
        "recheck": {"is_recheck": recheck_of is not None, "of": recheck_of},
        "settings": settings,
        "eval": {"final_accuracy": final.get("accuracy"), "final_step": final.get("steps_trained"),
                 "points": run["eval_points"]},
        "reward": {"tail_mean": run["reward_tail_mean"], "tail_steps": settings["reward_tail_steps"],
                   "by_step": [round(v, 4) for v in run["reward_by_step"]]},
        "health": {k: run.get(k) for k in ("abs_diff_mean", "abs_diff_max", "kl_mean", "kl_max", "steps_done",
                                           "steps_wanted", "rc", "oom_lines", "not_finite_metrics")},
        "time_to_target": time_to_target(run, settings["target_score"]),
        "comparison": None,
        "band": None,
    }  # fmt: skip

    def done(state: str, priority: str, why: list[str]) -> dict:
        verdict.update(state=state, priority=priority, why=why, exit_code=EXIT[state])
        # The band's count once this run is in it: a baseline that did not fail is one more.
        counted = n + (role == "baseline" and state != FAIL)
        verdict["baselines"]["label"] = f"{min(counted, needed)}/{needed}"
        return verdict

    crossed = red_lines(run, settings)
    if crossed:
        return done(FAIL, "P1", crossed)
    if not baselines:
        return done(CALIBRATING, "P2", [f"no golden baseline yet: nothing to compare with ({needed} are needed for a band)"])  # fmt: skip
    verdict["comparison"] = compared = compare_with(run, baselines, settings)

    if n < needed:
        found, delta = compared["eval"], settings["delta_biz_eval"]
        lost = found["ci95"][1] < -delta
        why = (
            f"{n} of {needed} baselines, no band: the paired eval difference against {compared['reference']} is "
            f"{found['diff']:+.4f}, 95% interval [{found['ci95'][0]:+.4f}, {found['ci95'][1]:+.4f}], "
            f"{'below' if lost else 'not below'} -{delta:g}"
        )
        return done(FAIL if lost else CALIBRATING, "P2", [why])

    severe = settings["severe_factor"]
    band = {
        "eval": {
            **band_of([b["eval_final"]["accuracy"] for b in baselines], settings["delta_biz_eval"], severe),
            "value": final["accuracy"],
        },
        "reward": {
            **band_of([b["reward_tail_mean"] for b in baselines], settings["delta_biz_reward"], severe),
            "value": run["reward_tail_mean"],
        },
    }
    verdict["band"] = band
    below_severe = [
        f"{name} {b['value']:.4f} is below {b['severe_line']:.4f} (mean {b['mean']:.4f} - {severe:g} x T {b['T']:.4f})"
        for name, b in band.items()
        if b["value"] < b["severe_line"]
    ]
    if below_severe:
        return done(FAIL, "P3", below_severe)
    edge = [
        f"{name} {b['value']:.4f} is between {b['severe_line']:.4f} and {b['pass_line']:.4f}"
        for name, b in band.items()
        if b["value"] < b["pass_line"]
    ]
    if not edge:
        why = " and ".join(f"{name} {b['value']:.4f} >= {b['pass_line']:.4f}" for name, b in band.items())
        return done(PASS, "P4", [f"{why} (mean - T of {n} baselines)"])
    if recheck_of is not None:
        return done(FAIL, "P5", [*edge, f"this is the re-run of {recheck_of}: still at the band's edge"])
    return done(RECHECK, "P5", [*edge, "re-run once with another seed (--recheck-of this verdict)"])


# ------------------------------------------------------------------ the baselines' store


def band_key(record: dict, recipe_sha256: str) -> dict:
    """What a band is of: a run that differs in any of it belongs to another band."""
    evaluated, inputs = record.get("eval") or {}, record.get("inputs") or {}
    return {
        "model_id": record.get("model_id"),
        "image_digest": record.get("image_digest"),
        "aiter_mode": record.get("aiter_mode"),
        "aiter_sha": record.get("aiter_sha"),
        "steps": record.get("steps_wanted"),
        "eval_sets_sha256": evaluated.get("sha256"),
        "eval_settings": evaluated.get("settings"),
        "recipe_sha256": recipe_sha256,
        **{name: inputs.get(name) for name in BAND_INPUTS},
    }


def band_problems(key: dict) -> list[str]:
    """Why a run cannot be put in a band: a band of an unknown input would take any run."""
    return [
        f"the run's record does not say its {name}"
        for name in ("image_digest", *BAND_INPUTS)
        if key.get(name) is None
    ]


def band_id(key: dict) -> str:
    return sha256_json(key)[:16]


def load_store(path: Path) -> dict:
    if not path.is_file():
        return {"schema": STORE_SCHEMA, "bands": {}}
    store = read_json(path)
    if store.get("schema") != STORE_SCHEMA:
        raise InputError(f"{path}: not a {STORE_SCHEMA} store")
    return store


def register(store: dict, key: dict, run: dict, needed: int) -> None:
    """Add a golden baseline to its band, with what a later run is paired with."""
    band = store["bands"].setdefault(band_id(key), {"key": key, "needed": needed, "runs": []})
    if run["run_id"] in {r["run_id"] for r in band["runs"]}:
        raise InputError(f"{run['run_id']} is already a baseline of band {band_id(key)}")
    if run["seed"] in {r["seed"] for r in band["runs"]}:
        raise InputError(
            f"band {band_id(key)} already has a baseline of seed {run['seed']}: each is of its own seed"
        )
    kept = ("run_id", "seed", "arm", "node", "eval_final", "eval_points", "reward_by_step", "reward_tail_mean",
            "abs_diff_mean", "kl_mean", "step_time_mean_s", "wall_s")  # fmt: skip
    band["runs"].append(
        {name: run.get(name) for name in kept} | {"steps": run["steps_done"], "registered_at": utc_now()}
    )


def recheck_problems(previous: dict, run: dict, band: str) -> list[str]:
    """Why a run is not the one re-run a NEEDS_RECHECK verdict asked for (empty: it is)."""
    problems = []
    if previous["state"] != RECHECK:
        problems.append(f"its state is {previous['state']}, not {RECHECK}")
    if previous["baselines"]["band"] != band:
        problems.append(
            f"it was judged against band {previous['baselines']['band']}, this run against {band}"
        )
    if (previous["arm"], previous["aklr_sha"]) != (run["arm"], run["aklr_sha"]):
        problems.append("it is of another candidate (arm or AKLR commit)")
    if previous["run_id"] == run["run_id"]:
        problems.append("it is this same run: a re-run is another run")
    if previous["seed"] == run["seed"]:
        problems.append(f"it has this run's seed {run['seed']}: the re-run takes another seed")
    return problems


# ------------------------------------------------------------------ one run, from its files


def recipe_settings(config: Path, model_id: str) -> tuple[dict, str]:
    """The thresholds the recipe gives a model's long run, and the digest of what the recipe runs: a threshold that
    moves does not start a new band."""
    import yaml

    recipe = yaml.safe_load(Path(config).read_text())["models"][model_id]["convergence"]
    settings = {
        "baselines_needed": recipe["baselines_needed"],
        "reward_tail_steps": recipe["reward_tail_steps"],
        "max_abs_diff": recipe["red_lines"]["abs_diff"],
        "max_kl": recipe["red_lines"]["train_rollout_kl"],
        "delta_biz_eval": recipe["delta_biz"]["eval"],
        "delta_biz_reward": recipe["delta_biz"]["reward"],
        "severe_factor": recipe["severe_factor"],
        "target_score": recipe["target_score"],
    }
    return settings, sha256_json({k: recipe.get(k) for k in ("steps", "skip_first", "eval")})


def beside(record_path: Path, recorded: str | None) -> Path | None:
    """A file the record names by its path on the node: beside the record, or one directory up."""
    if not recorded:
        return None
    name, here = Path(recorded).name, record_path.resolve().parent
    return next((p for p in (here / name, here.parent / name) if p.is_file()), None)


def judge_record(record_path: Path, *, config: Path, baselines: Path, role: str, register_run: bool = False,
                 previous: dict | None = None) -> dict:  # fmt: skip
    """The verdict of the run a record is of. `register_run` adds a baseline that did not fail to the store;
    `previous` is the NEEDS_RECHECK verdict this run is the re-run of."""
    record = read_json(record_path)
    if register_run and (role != "baseline" or record["arm"] != "off"):
        raise InputError("only an AKLR-off run judged as a baseline is registered")
    # P1 needs the scan the node made of the whole log: only the log's tail comes back.
    scan = record.get("log_scan") or {}
    if not all(isinstance(scan.get(name), int) for name in ("oom_lines", "not_finite_metrics")):
        raise InputError("the record has no log_scan with its two counts: P1 cannot be judged")
    settings, recipe_sha256 = recipe_settings(config, record["model_id"])
    run_json = beside(record_path, record.get("run_json"))
    scores = beside(record_path, (record.get("eval") or {}).get("scores_file"))
    run = load_run(
        record,
        run_json=read_json(run_json) if run_json else None,
        points=read_scores(scores) if scores else [],
        tail_steps=settings["reward_tail_steps"],
    )
    store = load_store(baselines)
    key = band_key(record, recipe_sha256)
    band = band_id(key)
    if previous and (wrong := recheck_problems(previous, run, band)):
        raise InputError(f"not the re-run {previous['run_id']} asked for: " + "; ".join(wrong))
    members = store["bands"].get(band, {"runs": []})["runs"]
    # A run that crashed before it said its inputs is still judged by P1, as long as no band is involved.
    if (problems := band_problems(key)) and (register_run or members):
        raise InputError("; ".join(problems))
    verdict = judge(
        run,
        [b for b in members if b["run_id"] != run["run_id"]],
        settings,
        role=role,
        recheck_of=previous["run_id"] if previous else None,
    )
    verdict["baselines"] |= {"band": band, "band_key": key}
    verdict["registered_as_baseline"] = register_run and verdict["state"] != FAIL
    if verdict["registered_as_baseline"]:
        register(store, key, run, settings["baselines_needed"])
        write_json(baselines, store)
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("judge", help="the verdict of one long run")
    sub.add_argument("--record", required=True, type=Path, help="the run's convergence_run.json")
    sub.add_argument("--config", required=True, type=Path, help="the recipe the run was made from")
    sub.add_argument(
        "--baselines", required=True, type=Path, help="the golden baselines' store; it may be absent"
    )
    sub.add_argument("--role", choices=("candidate", "baseline"), default="candidate")
    sub.add_argument("--recheck-of", type=Path, help="the NEEDS_RECHECK verdict this run is the re-run of")
    sub.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        verdict = judge_record(
            args.record,
            config=args.config,
            baselines=args.baselines,
            role=args.role,
            previous=read_json(args.recheck_of) if args.recheck_of else None,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"convergence_verdict: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    write_json(args.out_json, verdict)
    print(json.dumps({"state": verdict["state"], "priority": verdict["priority"], "why": verdict["why"][:3],
                      "baselines": verdict["baselines"]["label"], "eval": verdict["eval"]["final_accuracy"],
                      "reward_tail": verdict["reward"]["tail_mean"]}))  # fmt: skip
    return verdict["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
