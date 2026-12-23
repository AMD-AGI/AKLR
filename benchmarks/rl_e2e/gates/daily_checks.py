# SPDX-License-Identifier: MIT
"""What the daily pair is held to beside its speed and its step-by-step health (gates/pair_verdict.py): Miles's own
comparison of the weights, the eval after the last step, and the reward and KL loss of the last steps.

The two arms are two fully-async runs: the same prompts in the same order, not the same trajectories. Their eval and
their last steps are therefore held to a tolerance on means, never compared step against step.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import re
import statistics
from pathlib import Path

COMPARE = re.compile(r"\bPID(\d+)\] \[WeightChecker\] handle action=compare")
UNEQUAL = "check tensor equality failed"
EVAL_END = re.compile(r"metrics\.py:\d+ - eval (\d+): \{")
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261222
CURVE_STEPS = 5  # the steps of one point of the reward curve


def unequal_weights(log: str) -> list[str]:
    """Miles's --check-weight-update-equal: SGLang scrambles the engines' weights at start, the first sync writes them
    back, and each engine compares every tensor once. The lines of the tensors found unequal."""
    return [line.strip()[:300] for line in log.splitlines() if UNEQUAL in line]


def engines_compared(log: str) -> int:
    """How many engines compared their weights, told apart by the process that logged the line: four lines of one
    engine say nothing of the other three."""
    return len(set(COMPARE.findall(log)))


def steps_after_evals(log: str) -> set[int]:
    """The steps an eval delayed: Miles holds the engines for it, and the step after it starts late."""
    return {int(rollout) + 1 for rollout in EVAL_END.findall(log)}


def bootstrap_interval(differences: list[int]) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of the mean of paired differences, one a problem."""
    rng, n = random.Random(BOOTSTRAP_SEED), len(differences)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP_DRAWS))
    return means[math.floor(0.025 * BOOTSTRAP_DRAWS)], means[math.ceil(0.975 * BOOTSTRAP_DRAWS) - 1]


def last_eval(scores_file: Path) -> dict | None:
    """The last eval of a score file (runners/eval_scores_hook.py): the steps trained before it, and each problem's
    0 or 1. Miles logs the eval after step k under rollout id k - 1."""
    rows = []
    for line in scores_file.read_text().splitlines() if scores_file.is_file() else ():
        with contextlib.suppress(ValueError):  # a run that was killed as it wrote leaves a cut line
            rows.append(json.loads(line))
    if not rows:
        return None
    last = rows[-1]["rollout_id"]
    right = {
        (row["dataset"], row["index"]): int(bool(row["reward"])) for row in rows if row["rollout_id"] == last
    }
    return {"steps_trained": last + 1, "right": right}


def final_eval(scores: dict[str, Path], *, steps: int, delta: float, problems: int) -> dict:
    """The two arms' eval after their last step, problem by problem. It fails when AKLR on is worse than off by more
    than delta and the 95% interval of the difference lies below zero, and when an arm has no eval of the whole set
    after its last step."""

    def not_scored(why: str) -> dict:
        return {"pass": False, "off": None, "on": None, "why": why}

    points = {arm: last_eval(path) for arm, path in scores.items()}
    for arm, point in points.items():
        if point is None or (point["steps_trained"], len(point["right"])) != (steps, problems):
            found = f"{len(point['right'])} after step {point['steps_trained']}" if point else "none"
            return not_scored(
                f"the AKLR-{arm} arm was not scored on {problems} problems after step {steps}: {found}"
            )
    off, on = points["off"]["right"], points["on"]["right"]
    if off.keys() != on.keys():
        return not_scored("the two arms were not scored on the same problems")
    differences = [on[problem] - off[problem] for problem in sorted(off)]
    mean, (low, high) = sum(differences) / problems, bootstrap_interval(differences)
    solved = {"off": sum(off.values()), "on": sum(on.values())}
    return {
        "pass": not (mean < -delta and high < 0),
        "off": solved["off"] / problems,
        "on": solved["on"] / problems,
        "why": f"AKLR on {solved['on']}/{problems} against off {solved['off']}/{problems}: "
        f"{mean:+.3f} [{low:+.3f}, {high:+.3f}], tolerance {delta}",
    }


def _finite(steps: list[dict], name: str, window) -> list[float]:
    values = [row[name] for row in steps if row["step"] in window]
    return [value for value in values if value is not None and math.isfinite(value)]


def tail_window(steps: dict[str, list[dict]], ran: int, recipe: dict) -> dict:
    """The means over the last recipe["steps"] of the `ran` steps, AKLR on against off.

    The reward fails when it is lower by more than max(reward_delta, 2 standard errors of the difference) or when a
    step of the window lacks it; the KL loss when it is above kl_loss_ratio times the off arm's and higher by more
    than 2 standard errors. `curve` is the mean reward of every CURVE_STEPS steps of the whole run, for the page."""
    window = range(max(ran - recipe["steps"], 0), ran)

    def compare(name: str, needed: int) -> dict:
        values = {arm: _finite(rows, name, window) for arm, rows in steps.items()}
        off, on = (statistics.fmean(found) if found else None for found in (values["off"], values["on"]))
        found = {"off": off and round(off, 8), "on": on and round(on, 8)}
        if min(map(len, values.values())) < needed:
            return {"status": "INCOMPLETE" if name == "raw_reward" else "NOT_LOGGED", **found}
        noise = 2 * math.hypot(*(statistics.stdev(v) / math.sqrt(len(v)) for v in values.values()))
        if name == "raw_reward":
            failed = on - off < -max(recipe["reward_delta"], noise)
            limits = f"on - off >= -max({recipe['reward_delta']}, 2 se = {noise:.4f})"
        else:
            failed = on > recipe["kl_loss_ratio"] * off > 0 and on - off > noise
            limits = f"on <= {recipe['kl_loss_ratio']} x off, or within 2 se"
        return {"status": "FAIL" if failed else "PASS", **found, "limits": limits}

    metrics = {"reward": compare("raw_reward", len(window)), "kl_loss": compare("kl_loss", 2)}
    curve = []
    for first in range(0, ran, CURVE_STEPS):
        block = range(first, min(first + CURVE_STEPS, ran))
        rewards = {arm: _finite(rows, "raw_reward", block) for arm, rows in steps.items()}
        point = {arm: round(statistics.fmean(found), 5) if found else None for arm, found in rewards.items()}
        curve.append({"steps": [block[0], block[-1]], **point})
    held = all(metric["status"] in ("PASS", "NOT_LOGGED") for metric in metrics.values())
    return {"pass": held, "metrics": metrics, "curve": curve}
