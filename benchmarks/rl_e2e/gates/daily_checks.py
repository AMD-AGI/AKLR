# SPDX-License-Identifier: MIT
"""What the daily pair is held to beside its speed and its step-by-step health (checks 9, 11 and 12 of
gates/pair_verdict.py), and which steps an eval delayed. None of it costs a steady step.

The two arms are two fully-async runs: the same prompts in the same order, not the same trajectories. Their eval and
their last steps are therefore held to a tolerance on means, never compared step against step.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
from datetime import datetime
from pathlib import Path

from rl_e2e.gates.verify_target_served import ANSI

REQUESTED = "--check-weight-update-equal"  # in the command line the runner logs
COMPARE = re.compile(r"\bPID(\d+)\] \[WeightChecker\] handle action=compare")
UNEQUAL = "check tensor equality failed"
STAMP = r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.\d+)?[ \]]"
EVAL_START = re.compile(STAMP + r".*Pausing fully-async producer submissions for shared-engine eval")
EVAL_END = re.compile(STAMP + r".*metrics\.py:\d+ - eval (\d+): \{")
WITHIN, WORSE, BETTER, NOT_RUN = "WITHIN_TOLERANCE", "WORSE", "BETTER", "NOT_RUN"
BOOTSTRAP = {"draws": 10000, "seed": 20261222}
CURVE_STEPS = 5  # the steps of one point of the reward curve


def bootstrap_ci(diffs: list[float], *, draws: int, seed: int, level: float = 0.95) -> dict:
    """The percentile bootstrap interval of the mean of paired differences, one a problem."""
    n = len(diffs)
    if n == 0:
        raise ValueError("no paired problem to bootstrap")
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


def weight_update_equal(log_text: str, engines: int) -> dict:
    """Miles's --check-weight-update-equal: SGLang scrambles the engines' weights at start, the first sync writes them
    back, and each engine compares every tensor once. Every engine must have compared: they are told apart by the
    process that logged the line, since four lines of one engine say nothing of the other three."""
    text = ANSI.sub("", log_text)
    compares = COMPARE.findall(text)
    unequal = [line.strip()[:300] for line in text.splitlines() if UNEQUAL in line]
    requested = REQUESTED in text
    return {
        "pass": requested and len(set(compares)) >= engines and not unequal,
        "requested": requested,
        "compares": len(compares),
        "engines_compared": len(set(compares)),
        "unequal_tensors": len(unequal),
        "unequal_lines": unequal[:10],
    }


def eval_timing(log_text: str) -> list[dict]:
    """The evals of a run by its own log: the rollout id each was logged under, and how long it held the engines."""
    evals, started = [], None
    for line in ANSI.sub("", log_text).splitlines():
        if match := EVAL_START.search(line):
            started = started or match.group(1)
        elif match := EVAL_END.search(line):
            ended = match.group(1)
            wall = datetime.fromisoformat(ended) - datetime.fromisoformat(started) if started else None
            evals.append({"rollout_id": int(match.group(2)), "started": started, "ended": ended,
                          "wall_s": wall.total_seconds() if wall is not None else None})  # fmt: skip
            started = None
    return evals


def delayed_steps(evals: list[dict], steps: int) -> list[int]:
    """The steps an eval delayed, so that they are no steady steps: the one after the step it was logged under."""
    return sorted({e["rollout_id"] + 1 for e in evals if e["rollout_id"] + 1 < steps})


def last_eval(scores_file: Path | None) -> dict | None:
    """The last eval point of a score file (runners/eval_scores_hook.py)."""
    points = read_scores(scores_file) if scores_file and scores_file.is_file() else []
    if not points:
        return None
    point = points[-1]
    flat = [v for _, values in sorted(point["per_problem"].items()) for v in values]
    return {"rollout_id": point["rollout_id"], "steps_trained": point["steps_trained"], "datasets": sorted(point["per_problem"]),
            "problems": len(flat), "correct": sum(flat), "accuracy": sum(flat) / len(flat),
            "no_reward": point["no_reward"], "truncated": point["truncated"], "per_problem": flat, "at": point.get("at")}  # fmt: skip


def final_eval(scores: dict[str, Path | None], *, steps: int, delta: float, expect_problems: int) -> dict:
    """The two arms' eval after their last step, AKLR on minus AKLR off, problem by problem.

    WORSE, which fails: the mean difference is below -delta AND its 95% interval lies below zero. NOT_RUN, which fails
    too: an arm has no eval after its last step, or not of the whole eval set."""
    points = {arm: last_eval(path) for arm, path in scores.items()}
    result: dict = {"pass": False, "state": NOT_RUN, "delta": delta,
                    "arms": {arm: point and {k: v for k, v in point.items() if k != "per_problem"}
                             for arm, point in points.items()}}  # fmt: skip
    for arm, point in points.items():
        if point is None:
            return {**result, "why": f"no eval scores of the AKLR-{arm} arm"}
        if point["steps_trained"] != steps:
            return {**result, "why": f"the last eval of the AKLR-{arm} arm is after {point['steps_trained']} steps, "
                                     f"not after the run's last ({steps})"}  # fmt: skip
        if point["problems"] != expect_problems:
            return {**result, "why": f"the AKLR-{arm} arm was scored on {point['problems']} problems, the eval set "
                                     f"has {expect_problems}"}  # fmt: skip
    off, on = points["off"], points["on"]
    if off["datasets"] != on["datasets"]:
        return {**result, "why": "the two arms were not evaluated on the same problems"}
    pairs = list(zip(on["per_problem"], off["per_problem"]))
    gained, lost = sum(a > b for a, b in pairs), sum(a < b for a, b in pairs)
    ci = bootstrap_ci([float(a - b) for a, b in pairs], **BOOTSTRAP)
    worse = ci["mean"] < -delta and ci["hi"] < 0
    state = WORSE if worse else BETTER if ci["lo"] > 0 else WITHIN
    return {**result, "pass": not worse, "state": state,
            "paired": {"problems": len(pairs), "both_right": sum(a and b for a, b in pairs), "on_only": gained, "off_only": lost,
                       "neither": sum(not a and not b for a, b in pairs), "diff": round(ci["mean"], 4),
                       "ci95": [round(ci["lo"], 4), round(ci["hi"], 4)], "mcnemar_p": round(mcnemar_exact(gained, lost), 4)},
            "per_problem": {"off": off["per_problem"], "on": on["per_problem"]},
            "why": f"AKLR on {on['correct']}/{on['problems']} against off {off['correct']}/{off['problems']}: "
                   f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}], tolerance {delta}"}  # fmt: skip


def _values(run: dict, key: str, steps: range) -> list[float]:
    """The finite values of a metric over the steps given."""
    return [r[key] for r in run["per_step"] if r["step"] in steps and r.get(key) is not None and math.isfinite(r[key])]  # fmt: skip


def _mean_se(values: list[float]) -> tuple[float | None, float | None]:
    if len(values) < 2:
        return (values[0] if values else None), None
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def tail_window(
    runs: dict[str, dict], *, steps: int, window: int, reward_delta: float, kl_loss_ratio: float
) -> dict:
    """The means over the last `window` steps, AKLR on against off, with the standard error of each difference.

    The reward fails when it is lower by more than max(reward_delta, 2 standard errors) or when a step of the window
    lacks it; the KL loss when it is above kl_loss_ratio times the off arm's AND higher by more than 2 standard errors.
    `curve` is the mean reward of every CURVE_STEPS steps of the whole run, for the dashboard."""
    tail = range(max(steps - window, 0), steps)
    metrics, failed = {}, []
    for key, name in (("raw_reward", "reward"), ("kl_loss", "kl_loss"), ("loss", "loss")):
        values = {arm: _values(runs[arm], key, tail) for arm in ("off", "on")}
        (off, off_se), (on, on_se) = _mean_se(values["off"]), _mean_se(values["on"])
        n = {arm: len(found) for arm, found in values.items()}
        metric = {"off_mean": off, "on_mean": on, "off_se": off_se, "on_se": on_se}
        status = "PASS"
        if name == "reward" and min(n.values()) < len(tail):
            status = "INCOMPLETE"
        elif off is None or on is None:
            status = "NOT_LOGGED"
        else:
            diff, se = on - off, math.hypot(off_se or 0.0, on_se or 0.0)
            metric |= {"diff": diff, "se_diff": se}
            if name == "reward":
                metric["tolerance"] = max(reward_delta, 2 * se)
                metric["limits"] = f"on - off >= -max({reward_delta}, 2 se = {2 * se:.4f})"
                status = "FAIL" if diff < -metric["tolerance"] else "PASS"
            elif name == "kl_loss":
                metric["limits"] = f"on <= {kl_loss_ratio} x off, or within 2 se"
                metric["ratio"] = on / off if off else None
                status = "FAIL" if on > kl_loss_ratio * off > 0 and diff > 2 * se else "PASS"
            else:
                metric["limits"] = "reported"  # a few 1e-7 around zero: never judged
        metrics[name] = {k: round(v, 8) if isinstance(v, float) else v for k, v in metric.items()}
        metrics[name] |= {"n": n, "status": status}
        if status in ("FAIL", "INCOMPLETE"):
            failed.append(name)
    curve = []
    for first in range(0, steps, CURVE_STEPS):
        block = range(first, min(first + CURVE_STEPS, steps))
        point: dict = {"steps": [block[0], block[-1]]}
        for arm in ("off", "on"):
            mean, _ = _mean_se(_values(runs[arm], "raw_reward", block))
            point[arm] = None if mean is None else round(mean, 5)
        curve.append(point)
    reward = metrics["reward"]
    return {"pass": not failed, "steps": [tail[0], tail[-1]], "window": window, "metrics": metrics, "failed": failed, "curve": curve,
            "why": f"reward {reward['on_mean']:.4f} (on) against {reward['off_mean']:.4f} (off) over steps {tail[0]}-{tail[-1]}"
                   if "diff" in reward else "the raw reward of the last steps is not complete in both arms"}  # fmt: skip
