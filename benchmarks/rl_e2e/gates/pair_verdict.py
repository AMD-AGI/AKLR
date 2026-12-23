# SPDX-License-Identifier: MIT
"""The verdict on a Fully-Async 4+4 pair, AKLR off then on, one node, from the two runs' logs.

    PASS                       every check holds
    FAIL                       a check failed
    INSUFFICIENT_STEADY_STEPS  nothing else failed, but the arms share too few steady steps to be compared

The checks, with the limits of recipes/rl_e2e.yaml:

    runs_finished           both runs ended with every step they were asked for
    aklr_hooked_and_traced  the AKLR-on engines started with AKLR as they should, the AKLR-off ones without it
    weight_epochs           every AKLR-on engine counted every weight update; no log has a traceback
    convergence_screen      each metric of the steps from skip_first on, against a red line and against the AKLR-off
                            arm: a shifted policy, a broken gradient or degenerate generation. It does not prove that a
                            longer run converges as before. raw_reward only raises an alarm. Miles does not log the
                            entropy and the importance ratio with this recipe
    steady_state            min_steady_steps steps that are steady in both arms (classify_steps)
    e2e_no_regression       tok/GPU/s on those steps, at most MAX_E2E_REGRESSION_PCT below the AKLR-off arm
    rollout_memory          the memory of the rollout cards, at most max_rollout_hbm_delta_gib above it
    weight_update_equal     after the first sync every engine compared every tensor, and none was unequal
    routing_replay_guard    AKLR hooked no select_experts and served no whole MoE block
    final_eval              the fixed eval after the last step, problem by problem
    tail_window             the mean reward and KL loss of the last steps
"""

from __future__ import annotations

import itertools
import math
import statistics

from rl_e2e.gates import daily_checks, engine_log
from rl_e2e.gates.gate_common import HOOKS, count_failures

PASS, FAIL, INSUFFICIENT = "PASS", "FAIL", "INSUFFICIENT_STEADY_STEPS"
ALARM, NOT_LOGGED = "ALARM", "NOT_LOGGED"
COLD_START, BACKLOG = "cold_start", "cold_start_backlog"
ROLLOUT_BOUND, TRAIN_BOUND, READY = "rollout_bound", "train_bound", "steady_batch_ready"

NUM_GPUS, ROLLOUT_ENGINES = 8, 4
BACKLOG_ROLLOUT_S = 1.0  # a step whose exposed rollout wait is at most this waited for no rollout
# Miles's buffer holds two batches of 16 groups and blocks the producer when full: 16 left after a step took its
# batch means it was full
BUFFER_FULL_GROUPS = 16
TRAIN_BOUND_MIN_RUN = 3
MAX_ABS_DIFF_DELTA = 0.0010
MAX_KL_RATIO, MAX_KL_TREND = 1.25, 1.5
# the windows of the KL's trend, by step number: skip_first does not move them
KL_FIRST, KL_SECOND = range(3, 7), range(7, 12)
MAX_GRAD_SPIKE = 5.0
MAX_RESPONSE_LEN_DRIFT = 0.15
MIN_REWARD_RATIO = 0.5
MAX_E2E_REGRESSION_PCT = 3.0


def mean(values, digits: int) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), digits) if values else None


def series(steps: list[dict], name: str, window) -> list[float]:
    return [row[name] for row in steps if row["step"] in window and row[name] is not None]


# ------------------------------------------------------------------ steady state


def classify_steps(steps: list[dict], *, skip: int) -> dict[int, str]:
    """What kind of step each step of an arm is, from the exposed wait and the buffer depth Miles logs.

      cold_start           step 0
      rollout_bound        the step waited for the engines
      train_bound          in a run of steps that did not wait and found the buffer full, TRAIN_BOUND_MIN_RUN of them
                           at or after `skip`: the engines out-produce the trainer
      steady_batch_ready   did not wait, after some step has: its batch was produced since the buffer was empty
      cold_start_backlog   did not wait, before any step has: it trained on what the engines produced while step 0
                           compiled and loaded, and is short for that reason alone

    The middle three kinds are steady. A log that lacks the wait of a step has no steady step: nothing says which
    steps waited."""
    rows = {row["step"]: row for row in steps if row["step_time_s"] is not None}
    later = sorted(step for step in rows if step > 0)
    if any(rows[step]["rollout_s"] is None for step in later):
        return dict.fromkeys(rows, NOT_LOGGED)
    waited = [step for step in later if rows[step]["rollout_s"] > BACKLOG_ROLLOUT_S]
    full = [s for s in later if s not in waited and (rows[s]["queue_size"] or 0) >= BUFFER_FULL_GROUPS]
    train_bound: set[int] = set()
    # steps in a row have one difference to their place among the full ones
    for _, group in itertools.groupby(enumerate(full), key=lambda pair: pair[1] - pair[0]):
        run = [step for _, step in group]
        if sum(step >= skip for step in run) >= TRAIN_BOUND_MIN_RUN:
            train_bound |= set(run)

    def kind(step: int) -> str:
        if step == 0:
            return COLD_START
        if step in waited:
            return ROLLOUT_BOUND
        if step in train_bound:
            return TRAIN_BOUND
        return READY if waited and step > waited[0] else BACKLOG

    return {step: kind(step) for step in sorted(rows)}


def common_steady_steps(kinds: dict[str, dict[int, str]], delayed: set[int], skip: int) -> list[int]:
    """The steps from `skip` on that are steady in both arms. One an eval delayed measures the eval, not the step."""
    steady = (ROLLOUT_BOUND, TRAIN_BOUND, READY)
    off, on = ({step for step, kind in found.items() if kind in steady} for found in kinds.values())
    return sorted(step for step in (off & on) - delayed if step >= skip)


# ------------------------------------------------------------------ convergence-risk screen


def screen_abs_diff(off: list[dict], on: list[dict], window: list[int], max_on: float) -> dict:
    off_v, on_v = (mean(series(steps, "abs_diff", window), 6) for steps in (off, on))
    held = on_v is not None and off_v is not None and on_v <= max_on
    held = held and round(on_v - off_v, 6) <= MAX_ABS_DIFF_DELTA
    limits = {"on_max": max_on, "on_minus_off_max": MAX_ABS_DIFF_DELTA}
    return {"status": PASS if held else FAIL, "off": off_v, "on": on_v, "limits": limits}


def screen_kl(off: list[dict], on: list[dict], window: list[int], max_on: float) -> dict:
    """The level, the ratio to the off arm, and the trend: steps 7-11, and the steps after them, against steps 3-6."""

    def trend(steps) -> float | None:
        first, then = series(on, "train_rollout_kl", KL_FIRST), series(on, "train_rollout_kl", steps)
        if len(first) < len(KL_FIRST) or len(then) < len(steps):
            return None
        base = mean(first, 7)
        return round(mean(then, 7) / base, 4) if base else None

    off_v, on_v = (mean(series(steps, "train_rollout_kl", window), 7) for steps in (off, on))
    ratio = round(on_v / off_v, 4) if on_v is not None and off_v else None
    later = [row["step"] for row in on if row["step"] > KL_SECOND[-1]]
    trends = [trend(KL_SECOND), *([trend(later)] if len(later) >= 2 else [])]
    # each bound is written so that a value that is missing or not a number fails
    held = on_v is not None and on_v <= max_on and ratio is not None and ratio <= MAX_KL_RATIO
    held = held and all(found is not None and found < MAX_KL_TREND for found in trends)
    return {
        "status": PASS if held else FAIL,
        "off": off_v,
        "on": on_v,
        "second_half_over_first_half": trends,
        "limits": {
            "on_max": max_on,
            "on_over_off_max": MAX_KL_RATIO,
            "second_half_over_first_half_below": MAX_KL_TREND,
        },
    }


def screen_grad_norm(off: list[dict], on: list[dict], window: list[int]) -> dict:
    """Finite and without a spike on every step the AKLR-on arm ran, those before the window too, and not zero
    throughout the window. An off arm that gives no reference fails the check instead of switching it off."""
    norms = {row["step"]: row["grad_norm"] for row in on}
    finite = {step: v for step, v in norms.items() if v is not None and math.isfinite(v)}
    in_window, reference = series(on, "grad_norm", window), series(off, "grad_norm", window)
    median = statistics.median(reference) if reference and all(map(math.isfinite, reference)) else 0.0
    spikes = [step for step, v in finite.items() if v > MAX_GRAD_SPIKE * median]
    held = median > 0 and norms and len(finite) == len(norms) and any(v > 0 for v in in_window) and not spikes
    return {
        "status": PASS if held else FAIL,
        "off": mean(reference, 5),
        "on": mean(in_window, 5),
        "off_median": round(median, 5),
        "non_finite_steps": sorted(set(norms) - set(finite)),
        "spike_steps": spikes if median > 0 else [],
        "limits": {"spike_over_off_median_max": MAX_GRAD_SPIKE},
    }


def screen_response_len(off: list[dict], on: list[dict], window: list[int]) -> dict:
    off_v, on_v = (mean(series(steps, "mean_response_len", window), 1) for steps in (off, on))
    drift = round(on_v / off_v - 1.0, 4) if on_v is not None and off_v else None
    held = drift is not None and abs(drift) <= MAX_RESPONSE_LEN_DRIFT
    limits = {"abs_drift_max": MAX_RESPONSE_LEN_DRIFT}
    return {"status": PASS if held else FAIL, "off": off_v, "on": on_v, "limits": limits}


def screen_raw_reward(off: list[dict], on: list[dict], window: list[int]) -> dict:
    """An alarm, never a failure: tail_window judges the reward, on the last steps, against its own noise."""
    off_v, on_v = (mean(series(steps, "raw_reward", window), 5) for steps in (off, on))
    status = NOT_LOGGED if off_v is None or on_v is None else PASS
    if status == PASS and off_v > 0 and on_v < MIN_REWARD_RATIO * off_v:
        status = ALARM
    limits = {"alarm_below_on_over_off": MIN_REWARD_RATIO}
    return {"status": status, "off": off_v, "on": on_v, "limits": limits}


def convergence_screen(steps: dict[str, list[dict]], recipe: dict) -> dict:
    """Over the steps from skip_first on that both arms ran."""
    off, on = steps["off"], steps["on"]
    ran = {row["step"] for row in off} & {row["step"] for row in on}
    window = sorted(step for step in ran if step >= recipe["skip_first"])
    metrics = {
        "abs_diff": screen_abs_diff(off, on, window, recipe["max_abs_diff"]),
        "train_rollout_kl": screen_kl(off, on, window, recipe["max_kl"]),
        "grad_norm": screen_grad_norm(off, on, window),
        "mean_response_len": screen_response_len(off, on, window),
        "raw_reward": screen_raw_reward(off, on, window),
    }
    return {"pass": all(m["status"] != FAIL for m in metrics.values()), "steps": window, "metrics": metrics}


# ------------------------------------------------------------------ throughput and memory


def steady_means(steps: list[dict], common: list[int]) -> dict:
    """One arm on the common steady steps: the step time and its parts, and the response tokens trained per second of
    those steps on every GPU of the node (None where a step does not log them)."""
    rows = [row for row in steps if row["step"] in common]
    tokens = [(row["num_training_samples"] or 0) * (row["mean_response_len"] or 0) for row in rows]
    seconds = sum(row["step_time_s"] for row in rows)
    return {
        "global_step_time_mean_s": mean((row["step_time_s"] for row in rows), 3),
        "rollout_wait_s": mean((row["rollout_s"] for row in rows), 3),
        "actor_update_s": mean((row["actor_s"] for row in rows), 3),
        "ref_logprob_s": mean((row["ref_logprob_s"] for row in rows), 3),
        "weight_sync_s": mean((row["weight_sync_s"] for row in rows), 3),
        "tok_per_gpu_s": round(sum(tokens) / (seconds * NUM_GPUS), 1) if tokens and all(tokens) else None,
    }


def e2e_no_regression(steady: dict[str, dict]) -> dict:
    """Without a common steady step nothing is judged here: steady_state carries the outcome."""
    off, on = steady["off"]["tok_per_gpu_s"], steady["on"]["tok_per_gpu_s"]
    check = {"off": off, "on": on, "limits": {"delta_pct_min": -MAX_E2E_REGRESSION_PCT}}
    if on is None or not off:
        return {"pass": steady["on"]["global_step_time_mean_s"] is None, **check}
    delta = round((on / off - 1.0) * 100.0, 2)
    return {"pass": delta >= -MAX_E2E_REGRESSION_PCT, **check, "delta_pct": delta}


def rollout_memory(memory: dict[str, float | None], max_delta_gib: float) -> dict:
    """Nothing is judged where neither arm has samples."""
    off, on = memory["off"], memory["on"]
    check = {"off": off, "on": on, "limits": {"on_minus_off_max_gib": max_delta_gib}}
    if off is None and on is None:
        return {"pass": True, "status": NOT_LOGGED, **check}
    return {"pass": None not in (off, on) and round(on - off, 2) <= max_delta_gib, **check}


# ------------------------------------------------------------------ the verdict


def mechanism_checks(logs: dict[str, str], updates: int) -> dict[str, dict]:
    """How AKLR and Miles's weight updates lived in the engines, by what the two logs say: {name: {pass, problems, and
    what the page shows}}. The engines got `updates` weight updates."""
    schedulers = engine_log.read_schedulers(logs["on"])
    hooks = {arm: list(map(int, HOOKS.findall(log))) for arm, log in logs.items()}
    not_started = engine_log.start_problems(logs["on"], schedulers, ROLLOUT_ENGINES)
    if hooks["off"]:
        not_started.append("the AKLR-off arm's engines hooked AKLR: it is no control arm")
    miscounted = engine_log.epoch_problems(schedulers, updates)
    for arm, log in logs.items():
        if failures := count_failures(log):
            miscounted.append(f"{failures} failure lines in the AKLR-{arm} arm's log")
    epochs = [epoch for scheduler in schedulers.values() for epoch, _ in scheduler["epochs"]]
    unequal = {arm: daily_checks.unequal_weights(log) for arm, log in logs.items()}
    not_equal = [f"AKLR {arm}: {line}" for arm, lines in unequal.items() for line in lines[:5]]
    for arm, log in logs.items():
        if (compared := daily_checks.engines_compared(log)) < ROLLOUT_ENGINES:
            not_equal.append(f"AKLR {arm}: {compared} of {ROLLOUT_ENGINES} engines compared their weights")

    def check(problems: list[str], **shown) -> dict:
        return {"pass": not problems, "problems": problems, **shown}

    return {
        "aklr_hooked_and_traced": check(not_started, off=len(hooks["off"]), on=max(hooks["on"], default=0)),
        "weight_epochs": check(miscounted, on=max(epochs, default=0), limits=updates),
        "weight_update_equal": check(not_equal, off=len(unequal["off"]), on=len(unequal["on"]), limits=0),
        "routing_replay_guard": check(engine_log.replay_problems(schedulers)),
    }


def judge(arms: dict[str, dict], recipe: dict, *, eval_problems: int) -> dict:
    """`arms` holds each arm's {rc, log (its text), steps and memory_gib (miles_log.py), scores_file}; `recipe` is the
    pair's part of recipes/rl_e2e.yaml."""
    logs, steps, memory, scores = (
        {arm: run[name] for arm, run in arms.items()}
        for name in ("log", "steps", "memory_gib", "scores_file")
    )
    delayed = {step for log in logs.values() for step in daily_checks.steps_after_evals(log)}
    kinds = {arm: classify_steps(rows, skip=recipe["skip_first"]) for arm, rows in steps.items()}
    common = common_steady_steps(kinds, delayed, recipe["skip_first"])
    steady = {arm: steady_means(rows, common) for arm, rows in steps.items()}
    ran = {arm: len(rows) for arm, rows in steps.items()}
    codes = {arm: run["rc"] for arm, run in arms.items()}
    checks = {
        "runs_finished": {
            "pass": not any(codes.values()) and set(ran.values()) == {recipe["steps"]},
            **ran,
            "limits": recipe["steps"],
            "exit_codes": codes,
        },
        **mechanism_checks(logs, recipe["steps"] + 1),  # the first sync, then one a step
        "convergence_screen": convergence_screen(steps, recipe),
        "steady_state": {
            "pass": len(common) >= recipe["min_steady_steps"],
            "on": len(common),
            "limits": f">= {recipe['min_steady_steps']}",
            "kinds": kinds,
        },
        "e2e_no_regression": e2e_no_regression(steady),
        "rollout_memory": rollout_memory(memory, recipe["max_rollout_hbm_delta_gib"]),
        "final_eval": daily_checks.final_eval(
            scores, steps=recipe["steps"], delta=recipe["eval"]["delta"], problems=eval_problems
        ),
        "tail_window": daily_checks.tail_window(steps, recipe["steps"], recipe["tail_window"]),
    }
    failed = [name for name, check in checks.items() if not check["pass"] and name != "steady_state"]
    is_comparable = checks["steady_state"]["pass"]
    return {
        "state": FAIL if failed else PASS if is_comparable else INSUFFICIENT,
        "failed_checks": failed,
        "checks": checks,
        "steady": {"steps": common, **steady},
    }
