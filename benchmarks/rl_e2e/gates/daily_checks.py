#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""What the daily pair is held to beside its speed and its step-by-step health, none of it costing a steady step:

    weight_update_equal   Miles was started with --check-weight-update-equal: SGLang scrambles the engines' weights
                          at start, the first weight sync writes them all back, and the weight checker compares
                          every tensor once (`[WeightChecker] handle action=compare`). No tensor may be unequal.
                          It runs before the first step and never again: a steady step pays nothing for it.
    final_eval            the fixed eval after the LAST step of each arm (MATH-500, 100 problems, greedy, one
                          sample a problem): AKLR on against AKLR off problem by problem. The two arms are two
                          fully-async runs: the same prompts in the same order, not the same trajectories. They
                          are held to a tolerance, not to equality: the pair fails only when the AKLR-on arm is
                          worse by more than `delta` AND the paired difference's 95% interval lies below zero.
    tail_window           the mean raw reward (and the KL loss) of the last `window` steps of each arm, with the
                          standard error of the difference: the same tolerance, never step against step.
    eval_timing           when each eval ran in a log and how long it held the engines: an eval after step k
                          delays step k + 1 (measured 2026-12-21: 87 s -> 160 s), so that step is no steady step.
                          The daily pair evaluates after its last step only, and no step of it is delayed.

Read by gates/g3_verdict.py (the pair's verdict) and rl_e2e/run_track_b.py. Standard library only.
"""

from __future__ import annotations

import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.convergence_verdict import bootstrap_ci, mcnemar_exact, read_scores

REQUESTED = "--check-weight-update-equal"
COMPARE = re.compile(r"\[WeightChecker\] handle action=compare")
UNEQUAL = re.compile(r"check tensor equality failed")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.\d+)?[ \]]"
EVAL_START = re.compile(STAMP + r".*Pausing fully-async producer submissions for shared-engine eval")
EVAL_END = re.compile(STAMP + r".*metrics\.py:\d+ - eval (\d+): \{")
EQUIVALENT, WORSE, BETTER, NOT_RUN = "WITHIN_TOLERANCE", "WORSE", "BETTER", "NOT_RUN"


# who logged a line: the engine's own process (Miles's `PID<n>]`), else the Ray actor it runs under
ENGINE = re.compile(r"\bPID(\d+)\]|\((\w+ pid=\d+)\)")


def weight_update_equal(log_text: str, engines: int = 1) -> dict:
    """Whether a run asked for the weight-update check, which engines compared, and how many tensors were unequal.
    `pass`: asked for, nothing unequal, and a comparison by each engine. An engine is told by the process that
    logged the line: with several engines, four lines of one process say nothing of the other three, and lines
    that name no process cannot show which engines compared at all."""
    text = ANSI.sub("", log_text)
    lines = [line for line in text.splitlines() if COMPARE.search(line)]
    unequal = [line.strip()[:300] for line in text.splitlines() if UNEQUAL.search(line)]
    compared = {found[0] for line in lines if (found := ENGINE.search(line))}
    # the runner's command line, or Miles's own dump of its parsed arguments
    requested = REQUESTED in text or bool(re.search(r"check_weight_update_equal \.{3,} True", text))
    covered = bool(lines) if engines <= 1 else len(compared) >= engines
    return {"pass": requested and covered and not unequal, "requested": requested, "compares": len(lines),
            "engines": engines, "engines_compared": len(compared), "unequal_tensors": len(unequal),
            "unequal_lines": unequal[:10]}  # fmt: skip


def _epoch(stamp: str) -> float:
    return datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").timestamp()


def eval_timing(log_text: str) -> list[dict]:
    """The evals of a run by its own log: the rollout id each was logged under, when the producers were paused
    for it and when its metrics were logged, and the seconds between (what the eval held the engines for)."""
    evals, started = [], None
    for line in ANSI.sub("", log_text).splitlines():
        if "shared-engine eval" in line:
            match = EVAL_START.search(line)
            if match and started is None:
                started = match.group(1)
        elif " - eval " in line:
            match = EVAL_END.search(line)
            if match:
                wall = _epoch(match.group(1)) - _epoch(started) if started else None
                evals.append({"rollout_id": int(match.group(2)), "started": started, "ended": match.group(1),
                              "wall_s": round(wall, 1) if wall is not None else None})  # fmt: skip
                started = None
    return evals


def delayed_steps(evals: list[dict], steps: int) -> list[int]:
    """The train steps an eval delayed: the step after the one it was logged under, where the run has one."""
    return sorted({e["rollout_id"] + 1 for e in evals if e["rollout_id"] + 1 < steps})


def last_eval(scores_file: str | Path | None, dataset: str | None = None) -> dict | None:
    """The last eval point of a score file (runners/eval_scores_hook.py), one dataset of it or all."""
    if not scores_file or not Path(scores_file).is_file():
        return None
    points = read_scores(scores_file)
    if not points:
        return None
    point = points[-1]
    per_problem = {d: v for d, v in point["per_problem"].items() if dataset is None or d == dataset}
    flat = [v for d in sorted(per_problem) for v in per_problem[d]]
    if not flat:
        return None
    return {"rollout_id": point["rollout_id"], "steps_trained": point["steps_trained"], "datasets": sorted(per_problem),
            "problems": len(flat), "correct": sum(flat), "accuracy": sum(flat) / len(flat),
            "no_reward": point["no_reward"], "truncated": point["truncated"], "evals_in_file": len(points),
            "per_problem": flat, "at": point.get("at")}  # fmt: skip


def final_eval(scores: dict[str, str | Path | None], *, steps: int, delta: float = 0.05, dataset: str | None = None,
               draws: int = 10000, seed: int = 20261222, expect_problems: int | None = None) -> dict:  # fmt: skip
    """The two arms' eval after their last step, AKLR on minus AKLR off, problem by problem.

    states: WITHIN_TOLERANCE (the pair holds), BETTER (the interval lies above zero: reported, holds), WORSE
    (the mean is below -delta and the interval's upper end below zero: fails), NOT_RUN (an arm has no eval after
    its last step, or the arms were not asked the same problems: fails, the eval is part of the daily pair)."""
    arms = {arm: last_eval(path, dataset) for arm, path in scores.items()}
    result: dict = {"pass": False, "state": NOT_RUN, "delta": delta, "dataset": dataset or "all",
                    "arms": {arm: ({k: v for k, v in point.items() if k != "per_problem"} if point else None)
                             for arm, point in arms.items()}}  # fmt: skip
    missing = [arm for arm, point in arms.items() if point is None]
    if missing:
        return {**result, "why": f"no eval scores of the AKLR-{' / AKLR-'.join(missing)} arm"}
    off, on = arms["off"], arms["on"]
    late = [arm for arm, point in arms.items() if point["steps_trained"] != steps]
    if late:
        return {**result, "why": f"the last eval of the AKLR-{late[0]} arm is after {arms[late[0]]['steps_trained']} "
                                 f"steps, not after the run's last ({steps})"}  # fmt: skip
    if off["problems"] != on["problems"] or off["datasets"] != on["datasets"]:
        return {**result, "why": "the two arms were not evaluated on the same problems"}
    if expect_problems is not None and off["problems"] != expect_problems:
        # the two arms agree with each other and not with the eval set: an eval cut short in both alike
        return {
            **result,
            "why": f"the arms were scored on {off['problems']} problems, the eval set has {expect_problems}",
        }
    diffs = [a - b for a, b in zip(on["per_problem"], off["per_problem"])]
    gained, lost = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    ci = bootstrap_ci([float(d) for d in diffs], draws=draws, seed=seed)
    worse = ci["mean"] < -delta and ci["hi"] < 0
    state = WORSE if worse else BETTER if ci["lo"] > 0 else EQUIVALENT
    return {**result, "pass": not worse, "state": state,
            "paired": {"problems": len(diffs), "both_right": sum(a and b for a, b in zip(on["per_problem"], off["per_problem"])),
                       "on_only": gained, "off_only": lost, "neither": sum(not a and not b for a, b in zip(on["per_problem"], off["per_problem"])),
                       "diff": round(ci["mean"], 4), "ci95": [round(ci["lo"], 4), round(ci["hi"], 4)],
                       "bootstrap_draws": draws, "mcnemar_p": round(mcnemar_exact(gained, lost), 4)},
            "per_problem": {"off": off["per_problem"], "on": on["per_problem"]},
            "why": f"AKLR on {on['correct']}/{on['problems']} against off {off['correct']}/{off['problems']}: "
                   f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}], tolerance {delta}"}  # fmt: skip


def _window(run: dict | None, key: str, steps: list[int]) -> list[float]:
    rows = {row["step"]: row.get(key) for row in (run or {}).get("per_step", [])}
    return [float(rows[s]) for s in steps if rows.get(s) is not None and math.isfinite(float(rows[s]))]


def _mean_se(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.fmean(values), (
        statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    )


def tail_window(runs: dict[str, dict | None], *, steps: int, window: int = 10, reward_delta: float = 0.05,
                kl_loss_ratio: float = 1.5, width: int = 5) -> dict:  # fmt: skip
    """The last `window` steps of each arm: the mean raw reward and the mean KL loss, AKLR on against off, with
    the standard error of each difference (the steps of an arm as the sample).

    The reward fails when the AKLR-on mean is lower by more than max(reward_delta, 2 standard errors of the
    difference); the KL loss when it is higher by more than `kl_loss_ratio` times AND by more than 2 standard
    errors. `curve`: the mean reward of every `width` steps of the whole run, both arms (what the board draws)."""
    tail = list(range(max(steps - window, 0), steps))
    result: dict = {
        "steps": [tail[0], tail[-1]] if tail else [],
        "window": window,
        "metrics": {},
        "failed": [],
    }
    for key, name in (("raw_reward", "reward"), ("kl_loss", "kl_loss"), ("loss", "loss")):
        off, on = _window(runs.get("off"), key, tail), _window(runs.get("on"), key, tail)
        (off_mean, off_se), (on_mean, on_se) = _mean_se(off), _mean_se(on)
        metric = {
            "off_mean": off_mean,
            "on_mean": on_mean,
            "off_se": off_se,
            "on_se": on_se,
            "n": {"off": len(off), "on": len(on)},
        }
        if off_mean is None or on_mean is None:
            result["metrics"][name] = {**metric, "status": "NOT_LOGGED"}
            if name == "reward":  # the reward is what the window is for: a window without it holds nothing
                result["failed"].append(name)
            continue
        if name == "reward" and min(len(off), len(on)) < len(tail):
            # a mean of a few of the window's steps is not the window's
            result["metrics"][name] = {**metric, "status": "INCOMPLETE"}
            result["failed"].append(name)
            continue
        se = math.sqrt((off_se or 0.0) ** 2 + (on_se or 0.0) ** 2)
        metric.update(diff=on_mean - off_mean, se_diff=se)
        if name == "reward":
            tolerance = max(reward_delta, 2 * se)
            bad = on_mean - off_mean < -tolerance
            metric.update(
                limits=f"on - off >= -max({reward_delta}, 2 se = {2 * se:.4f})", tolerance=tolerance
            )
        elif name == "kl_loss":
            bad = off_mean > 0 and on_mean > kl_loss_ratio * off_mean and on_mean - off_mean > 2 * se
            metric.update(
                limits=f"on <= {kl_loss_ratio} x off, or within 2 se",
                ratio=on_mean / off_mean if off_mean else None,
            )
        else:  # the loss itself is a few 1e-7 around zero: shown, never judged
            bad = False
            metric["limits"] = "reported"
        metric["status"] = "FAIL" if bad else "PASS"
        if bad:
            result["failed"].append(name)
        result["metrics"][name] = {k: (round(v, 8) if isinstance(v, float) else v) for k, v in metric.items()}
    curve = []
    for first in range(0, steps, width):
        block = list(range(first, min(first + width, steps)))
        row = {"steps": [block[0], block[-1]]}
        for arm in ("off", "on"):
            values = _window(runs.get(arm), "raw_reward", block)
            row[arm] = round(statistics.fmean(values), 5) if values else None
        curve.append(row)
    reward = result["metrics"].get("reward", {})
    logged = reward.get("status") != "NOT_LOGGED"
    return {**result, "pass": logged and not result["failed"], "curve": curve,
            "why": "no raw reward in the last steps of an arm" if not logged else
                   f"reward {reward['on_mean']:.4f} (on) against {reward['off_mean']:.4f} (off) over steps {tail[0]}-{tail[-1]}"}  # fmt: skip
