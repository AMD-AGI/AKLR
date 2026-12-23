#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The verdict of gate G3 (L2, Fully-Async 4+4, AKLR off then on, one node) from what its two runs left: the run
JSONs (profilers/parse_baseline_logs.py) under --out and the runs' logs under --logs. rl_e2e/run_track_b.py
calls it in the job; it reads the same files again wherever they were fetched to.

Its states, and the exit code of each:

    PASS                       0  every check below holds
    FAIL                       1  a check failed
    NEEDS_TOPUP                3  nothing failed, but the two arms share fewer than --min-steady-steps legal steady
                                  steps: run the pair once more with the step count it names (at most
                                  --topup-steps more, never above --max-steps), then judge that pair with --topup-done
    INSUFFICIENT_STEADY_STEPS  4  the same after the one top-up (or with no room for one): terminal, not a pass

What it checks:

  1-3  both runs finished; the AKLR-on engines hooked and traced, the AKLR-off ones did not; every weight update
       moved AKLR's weight epoch in every engine, and no log has a traceback.
  4    Convergence-risk screen, over the gate window (steps >= --skip-first): an absolute red line and a bound
       relative to the AKLR-off arm of the same node. abs_diff, train_rollout_kl (mean, ratio to off, second half
       against first half), tis_clip_ratio, grad_norm, policy_entropy, mean_response_len; raw_reward only raises
       an alarm. A metric the log does not carry is NOT_LOGGED, named, and neither passed nor failed.
       THIS IS PRELIMINARY RISK SCREENING. Twelve steps can catch a shifted policy distribution, a broken gradient
       or degenerate generation early; they cannot show that a 50-100 step run converges as before (L4 does).
  5    Steady state. A fully async run trains its first steps on what the engines produced while step 0 compiled
       and loaded: those steps wait for no rollout and are short. They are cold-start backlog and are dropped. A
       step that waits for no rollout because the engines out-produce the trainer is not: it is the train_bound
       steady state and is kept. See classify_arm() for how the two are told apart from what Miles logs.
  6    E2E Effective tok/GPU/s on the common legal steady steps is not more than --max-e2e-regression-pct below
       the AKLR-off arm.
  7    Rollout HBM is not more than --max-rollout-hbm-delta-gib above the AKLR-off arm (when the runs have
       memory samples). What is compared is the level held, the 95th percentile of the samples (--hbm-stat p95,
       the default); --hbm-stat peak compares the highest sample of each arm, one 10 s sample of a transient.
  8    Rollout net gain. `Rollout Active tok/GPU/s` judges it when the log carries the generation-side fields and
       the pair is rollout_bound. Otherwise the documented degrade applies: rollout_bound and NOT_INSTRUMENTED:
       ruler A (the calibrated one-card sweep, --sweep-verdict) together with E2E tok/GPU/s and the exposed
       rollout wait; train_bound: ruler A alone judges the rollout gain, and this pair (ruler B) only has to hold
       check 6 and the screen. A regression ruler A found fails the gate; a gain not confirmed fails it only with
       --require-rollout-gain.


The daily pair (rl_e2e/run_track_b.py; 25 steps an arm, run once: --fixed-length) is held to four more, each only
when it is asked for (gates/daily_checks.py; none of them costs a steady step):

  3    with --expect-weight-epochs N: every engine logged the weight epochs 1..N (S steps make S + 1).
  9    --expect-weight-update-equal: both arms ran with Miles's --check-weight-update-equal, the engines
       compared every tensor after the first weight sync, and none was unequal.
  10   --expect-r3-guard: the AKLR-on arm hooked no select_experts and served no whole MoE block (the rollout
       routing replay records the routed experts inside select_experts).
  11   --eval-scores-off / --eval-scores-on: the fixed eval after each arm's LAST step, AKLR on against off
       problem by problem (McNemar, bootstrap interval). Two fully-async runs share their prompts, not their
       trajectories: the arm fails only when it is worse by more than --eval-delta AND the interval is below 0.
  12   --tail-window N: the mean raw reward and KL loss of the last N steps, with the standard error of the
       difference; a tolerance on window means, never step against step.

An eval holds the engines: the step after one starts late (87 s -> 160 s measured). Such a step is not a steady
step (check 5, `eval_delayed_steps`); the daily pair evaluates after its last step only, so none of its steps is.

Health fields carried along, not gated: engine_startup_s and freeze_gc_failed_count of each arm.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.gates import daily_checks, verify_target_served
from rl_e2e.gates.gate_common import read_evidence, write_json
from rl_e2e.profilers.parse_baseline_logs import NOT_INSTRUMENTED, engine_health, rollout_active

PASS, FAIL, NEEDS_TOPUP, INSUFFICIENT = "PASS", "FAIL", "NEEDS_TOPUP", "INSUFFICIENT_STEADY_STEPS"
EXIT_CODES = {PASS: 0, FAIL: 1, NEEDS_TOPUP: 3, INSUFFICIENT: 4}
NOT_LOGGED, ALARM = "NOT_LOGGED", "ALARM"
ROLLOUT_BOUND, TRAIN_BOUND = "rollout_bound", "train_bound"
COLD_START, BACKLOG = "cold_start", "cold_start_backlog"
UNDETERMINED = "undetermined"
READY, MIXED = "steady_batch_ready", "mixed"
LEGAL = (ROLLOUT_BOUND, TRAIN_BOUND, READY)
POSITIONING = (
    "preliminary risk screening: it catches a shifted policy distribution, a broken gradient or degenerate "
    "generation within the steps run; it does not prove that a 50-100 step run converges as before (L4 does)"
)

# The defaults of the screen and of the steady-state rules (design report 3.4(3), 3.5(1))
BACKLOG_ROLLOUT_S = 1.0  # a step whose exposed rollout wait is at most this waited for no rollout
MIN_STEADY_STEPS = 6
TOPUP_STEPS, MAX_STEPS = 6, 18
BUFFER_CAPACITY_GROUPS = 32  # Miles: floor(--async-data-buffer-capacity-factor 2.0 * --rollout-batch-size 16)
ROLLOUT_BATCH_GROUPS = 16
TRAIN_BOUND_MIN_RUN = 3
MAX_ABS_DIFF, MAX_ABS_DIFF_DELTA = 0.0080, 0.0010
MAX_KL, MAX_KL_RATIO, MAX_KL_TREND = 0.00030, 1.25, 1.5
KL_FIRST, KL_SECOND = (3, 6), (7, 11)  # the trend's windows, by step number: not moved by --skip-first
MAX_TIS_CLIP_DELTA = 0.02
MAX_GRAD_SPIKE = 5.0
MIN_ENTROPY_RATIO = 0.85
MAX_RESPONSE_LEN_DRIFT = 0.15
MIN_REWARD_RATIO = 0.5
MAX_E2E_REGRESSION_PCT = 3.0
MAX_ROLLOUT_HBM_DELTA_GIB = 4.0


def mean(values, digits: int = 3):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), digits) if values else None


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


# ------------------------------------------------------------------ steady state


def classify_arm(
    per_step: list[dict],
    *,
    skip: int,
    backlog_s: float = BACKLOG_ROLLOUT_S,
    capacity: int = BUFFER_CAPACITY_GROUPS,
    batch: int = ROLLOUT_BATCH_GROUPS,
    min_run: int = TRAIN_BOUND_MIN_RUN,
) -> dict:
    """Every step of one arm as cold_start (step 0), cold_start_backlog, rollout_bound or train_bound.

    The signals are Miles' own, per step: the exposed wait `perf/rollout_time` and the buffer depth
    `rollout/fully_async/queue_size` (groups left after the step took its batch; the buffer holds at most
    `capacity` groups and the producer blocks on a full one, so a depth of capacity - batch means it was full).
    Miles logs no count of batches produced and no time the producer stood blocked.

      * a step that waited (rollout_time > backlog_s) is rollout_bound: the trainer waited for the engines;
      * train_bound is shown by the buffer: a run of consecutive steps that did not wait and were each seen to
        find the buffer full, at least `min_run` of them at or after `skip`. Such a run is train_bound wherever
        it stands: a wait after it does not make it a backlog. The depth is read step by step: a step whose
        depth the log does not carry is not known to have been full and ends the run, and it does not hide what
        the other steps show (a buffer seen draining stays a backlog);
      * a step that did not wait, outside such a run and after some step has waited, found its batch ready
        after the buffer had been emptied: a legal steady step (steady_batch_ready), and no evidence of which
        side limits the arm;
      * a step that did not wait, outside such a run and before the first step that waited, trained on what
        step 0 left: backlog. With no depth in the log at all, a run that never waited cannot be told from a
        backlog: its steps are `undetermined`, none of them legal.

    The arm's legal steady steps are its rollout_bound, train_bound and steady_batch_ready steps at or after
    `skip`. Which side limits the arm is a question about the arm, answered by arm_regime().
    """
    rows = sorted((r for r in per_step if r.get("step_time_s") is not None), key=lambda r: r["step"])
    steps = [r["step"] for r in rows]
    by_step = {r["step"]: r for r in rows}
    waited = {s: (by_step[s].get("rollout_s") or 0.0) > backlog_s for s in steps}
    later = [s for s in steps if s >= 1]
    # a log without the exposed wait says nothing about which steps waited: no step of it is a legal steady step
    wait_logged = bool(later) and all(by_step[s].get("rollout_s") is not None for s in later)
    depth = {s: by_step[s].get("queue_size") for s in later}
    queue_steps = [s for s in later if depth[s] is not None]
    queue_logged = bool(later) and len(queue_steps) == len(later)
    full_depth = capacity - batch

    def queue_full(step: int) -> bool:
        return depth.get(step) is not None and depth[step] >= full_depth

    first_wait = next((s for s in later if waited[s]), None)
    # train_bound is shown by the buffer, not by a wait that happened to be short: runs of consecutive steps
    # that did not wait and were each seen to find the buffer full, with at least `min_run` of the run's steps
    # at or after `skip`. Such a run stands wherever it is in the arm: a wait after it does not turn it into a
    # backlog, and a wait before it does not make every later short wait train_bound.
    confirmed: set[int] = set()
    run: list[int] = []
    for s in [*later, None]:
        if s is not None and not waited[s] and queue_full(s) and (not run or s == run[-1] + 1):
            run.append(s)
            continue
        if sum(1 for step in run if step >= skip) >= min_run:
            confirmed |= set(run)
        run = [s] if s is not None and not waited[s] and queue_full(s) else []
    classes = {}
    for s in steps:
        if s == 0:
            classes[s] = COLD_START
        elif not wait_logged:
            classes[s] = NOT_LOGGED
        elif waited[s]:
            classes[s] = ROLLOUT_BOUND
        elif s in confirmed:
            classes[s] = TRAIN_BOUND
        elif first_wait is not None and s > first_wait:
            # after a wait the buffer was empty, so the batch this step found ready was produced since: a steady
            # step, but one short wait says nothing about which side limits the arm
            classes[s] = READY
        elif first_wait is not None:
            classes[s] = BACKLOG
        else:
            # never waited, and not in a run of steps seen full: a backlog where the depth says so, and not
            # determined where the log has no depth for the run at all
            classes[s] = BACKLOG if queue_steps else UNDETERMINED
    legal = [s for s in steps if s >= skip and classes[s] in LEGAL]
    return {
        "classes": {str(s): classes[s] for s in steps},
        "legal_steady_steps": legal,
        "backlog_steps": [s for s in steps if classes[s] == BACKLOG],
        "queue_full_steps": [s for s in later if queue_full(s)],
        "signals": {
            "exposed_wait_rollout_s": "logged" if wait_logged else NOT_LOGGED,
            "queue_size": "logged"
            if queue_logged
            else f"logged on {len(queue_steps)} of {len(later)} steps"
            if queue_steps
            else NOT_LOGGED,
            "steps_without_queue_size": [s for s in later if depth[s] is None],
            "batches_produced": NOT_LOGGED,
            "producer_blocked_s": NOT_LOGGED,
            "rule": "rollout_time, and queue_size step by step"
            if queue_steps
            else "rollout_time only: no buffer depth in the log, so steps that never waited are undetermined",
        },
    }


def arm_regime(classes: dict, steps: list[int]) -> str | None:
    """Which side limits an arm over the steps given: train_bound when every one of them is a step confirmed
    train_bound by the buffer; rollout_bound when none is; mixed otherwise. Not a majority of short waits: an arm
    that waits for its engines at some steps is not capped by training."""
    kinds = {classes[str(s)] for s in steps}
    if not kinds:
        return None
    if kinds == {TRAIN_BOUND}:
        return TRAIN_BOUND
    return ROLLOUT_BOUND if TRAIN_BOUND not in kinds else MIXED


def steady_state(runs: dict, args) -> dict:
    arms = {
        arm: classify_arm(
            (run or {}).get("per_step", []),
            skip=args.skip_first,
            backlog_s=args.backlog_rollout_s,
            capacity=args.buffer_capacity_groups,
            batch=args.rollout_batch_groups,
            min_run=args.train_bound_min_run,
        )
        for arm, run in runs.items()
    }
    # a step that started late because an eval held the engines measures the eval, not the step
    delayed = getattr(args, "eval_delayed", None) or {}
    for arm, info in arms.items():
        info["eval_delayed_steps"] = sorted(delayed.get(arm, ()))
    common = sorted((set(arms["off"]["legal_steady_steps"]) & set(arms["on"]["legal_steady_steps"]))
                    - {step for steps in delayed.values() for step in steps})  # fmt: skip
    regimes = {arm: arm_regime(info["classes"], common) for arm, info in arms.items()}
    for arm, info in arms.items():
        info["regime"] = regimes[arm]
    # The pair is train_bound only when both arms are: then neither arm's step time can show a rollout gain, and
    # ruler A alone judges it. In every other case (rollout_bound, or mixed: an arm, or one of the two arms, still
    # waits for its engines) the joint criteria apply, which are the stricter ones.
    values = set(regimes.values())
    regime = (
        None
        if not common
        else TRAIN_BOUND
        if values == {TRAIN_BOUND}
        else ROLLOUT_BOUND
        if values == {ROLLOUT_BOUND}
        else MIXED
    )
    result = {
        "common_legal_steady_steps": common,
        "num_common_legal_steady_steps": len(common),
        "min_steady_steps": args.min_steady_steps,
        "regime": regime,
        "arms": arms,
        "topup_done": bool(args.topup_done),
    }
    if len(common) >= args.min_steady_steps:
        return {"pass": True, "state": "OK", **result}
    total = min(args.steps + args.topup_steps, args.max_steps)
    if not args.topup_done and total > args.steps:
        return {
            "pass": False,
            "state": NEEDS_TOPUP,
            **result,
            "topup": {
                "total_steps": total,
                "added_steps": total - args.steps,
                "max_steps": args.max_steps,
                "times_allowed": 1,
                "how": "continue each arm's run by added_steps, so that an arm has run total_steps in all, and "
                "judge that with --topup-done; a pair started again from step 0 is not a top-up: its "
                "steps come on top of the ones already run",
            },
        }
    return {
        "pass": False,
        "state": INSUFFICIENT,
        **result,
        "reason": "the one top-up was run"
        if args.topup_done
        else f"no step left under the cap of {args.max_steps}",
    }


# ------------------------------------------------------------------ convergence-risk screen


def _series(run: dict | None, key: str, steps) -> list[float]:
    wanted = set(steps)
    return [r[key] for r in (run or {}).get("per_step", []) if r["step"] in wanted and r.get(key) is not None]


def _logged(run: dict | None, key: str, steps) -> bool:
    """Whether the arm logged the metric as a measurement: on every step, and not the constant 0.0 Miles writes for
    a quantity it did not compute (train/entropy_loss without an entropy term)."""
    values = _series(run, key, steps)
    return len(values) == len(set(steps)) and bool(values) and any(v != 0.0 for v in values)


def convergence_screen(runs: dict, window: list[int], args) -> dict:
    """Check 4. `window` is the gate window: the steps >= skip_first both arms ran."""
    on, off = runs["on"], runs["off"]
    metrics: dict[str, dict] = {}

    def record(name: str, status: str, **detail) -> None:
        metrics[name] = {"status": status, **detail}

    def both(key: str, digits: int):
        return mean(_series(on, key, window), digits), mean(_series(off, key, window), digits)

    # abs_diff: the red line, and not more than a margin above the off arm
    on_v, off_v = both("abs_diff", 6)
    if on_v is None or off_v is None:
        record(
            "abs_diff",
            FAIL,
            error="train_rollout_logprob_abs_diff is not in the log of an arm",
            on=on_v,
            off=off_v,
        )
    else:
        delta = round(on_v - off_v, 6)
        record(
            "abs_diff",
            PASS if on_v <= args.max_abs_diff and delta <= args.max_abs_diff_delta else FAIL,
            on=on_v,
            off=off_v,
            on_minus_off=delta,
            limits={"on_max": args.max_abs_diff, "on_minus_off_max": args.max_abs_diff_delta},
        )

    # train_rollout_kl: the red line, the ratio to the off arm, and the second half against the first
    on_v, off_v = both("train_rollout_kl", 7)
    # The windows of the trend are steps 3-6 and 7-11 by their numbers, whatever --skip-first is and however long
    # the run is. A longer run adds a second trend, its steps after 11 against the same steps 3-6. A run that
    # does not hold all of steps 3-11 has no trend to check, and the metric says so and fails: it is not passed
    # on a window that was moved to fit.
    first, second = list(range(KL_FIRST[0], KL_FIRST[1] + 1)), list(range(KL_SECOND[0], KL_SECOND[1] + 1))
    ran_on = {r["step"] for r in (on or {}).get("per_step", []) if r.get("train_rollout_kl") is not None}
    later = sorted(step for step in ran_on if step > KL_SECOND[1])

    def ratio_of(run, steps):
        a, b = (
            mean(_series(run, "train_rollout_kl", first), 7),
            mean(_series(run, "train_rollout_kl", steps), 7),
        )
        return round(b / a, 4) if a and b is not None else None

    def trend(run):
        return ratio_of(run, second)

    if on_v is None or off_v is None:
        record(
            "train_rollout_kl", FAIL, error="train_rollout_kl is not in the log of an arm", on=on_v, off=off_v
        )
    else:
        ratio = round(on_v / off_v, 4) if off_v > 0 else None
        on_trend = trend(on)
        enough = set(first) | set(second) <= ran_on
        on_later, enough_later = ratio_of(on, later), enough and len(later) >= 2
        failed = [
            name
            for name, bad in (
                # written so that a value that is not a number fails
                ("on_max", not (on_v <= args.max_kl)),
                ("on_over_off_max", ratio is None or not (ratio <= args.max_kl_ratio)),
                ("trend_not_checked", not enough),
                (
                    "second_half_over_first_half",
                    enough and (on_trend is None or not (on_trend < args.max_kl_trend)),
                ),
                (
                    "later_steps_over_first_half",
                    enough_later and (on_later is None or not (on_later < args.max_kl_trend)),
                ),
            )
            if bad
        ]
        record(
            "train_rollout_kl",
            FAIL if failed else PASS,
            on=on_v,
            off=off_v,
            on_over_off=ratio,
            second_half_over_first_half={
                "on": on_trend,
                "off": trend(off),
                "first_half_steps": first,
                "second_half_steps": second,
                "status": "CHECKED"
                if enough
                else f"NOT_CHECKED: the run does not hold all of steps {first[0]}-{second[-1]}",
            },
            later_steps_over_first_half={
                "on": on_later,
                "off": ratio_of(off, later),
                "later_steps": later,
                "status": "CHECKED" if enough_later else "NO_LATER_STEPS",
            },
            failed=failed,
            limits={
                "on_max": args.max_kl,
                "on_over_off_max": args.max_kl_ratio,
                "second_half_over_first_half_below": args.max_kl_trend,
            },
        )

    # tis_clip_ratio: only when Miles logged it (train/tis_clipfrac, with --use-tis)
    context = {
        "pg_clipfrac": dict(zip(("on", "off"), both("pg_clipfrac", 6))),
        "ess_ratio": dict(zip(("on", "off"), both("ess_ratio", 6))),
    }
    if _series(on, "tis_clip_ratio", window) and _series(off, "tis_clip_ratio", window):
        on_v, off_v = both("tis_clip_ratio", 6)
        delta = round(on_v - off_v, 6)
        record(
            "tis_clip_ratio",
            PASS if delta <= args.max_tis_clip_delta else FAIL,
            on=on_v,
            off=off_v,
            on_minus_off=delta,
            limits={"on_minus_off_max": args.max_tis_clip_delta},
            logged_beside=context,
        )
    else:
        record(
            "tis_clip_ratio",
            NOT_LOGGED,
            note="Miles logs train/tis_clipfrac only with --use-tis; the tail of the importance ratio is unscreened",
            logged_beside=context,
        )

    # grad_norm: finite on every step run, not zero throughout, and no step of the whole run (step 0 and the steps
    # before the window too) above a multiple of the off arm's steady median. A reference that is not one (no
    # value, not finite, zero) is a failure of the check, not a reason to skip it.
    every = [r.get("grad_norm") for r in (on or {}).get("per_step", [])]
    in_window = _series(on, "grad_norm", window)
    baseline = _series(off, "grad_norm", window)
    median = statistics.median(baseline) if baseline and all(_finite(v) for v in baseline) else None
    if not in_window:
        record("grad_norm", FAIL, error="grad_norm is not in the log of the AKLR-on arm")
    elif median is None or not median > 0:
        record(
            "grad_norm",
            FAIL,
            failed=["reference_unavailable"],
            off_median=median,
            error="the AKLR-off arm's grad_norm over the window is missing, not finite or zero: there is no "
            "reference to hold a spike to",
        )
    else:
        non_finite = [
            r["step"] for r in on["per_step"] if r.get("grad_norm") is None or not _finite(r["grad_norm"])
        ]
        finite = [r["grad_norm"] for r in on["per_step"] if _finite(r.get("grad_norm"))]
        worst = max(finite) if finite else float("nan")
        spikes = [
            r["step"]
            for r in on["per_step"]
            if _finite(r.get("grad_norm")) and r["grad_norm"] > args.max_grad_spike * median
        ]
        failed = [
            name
            for name, bad in (
                ("finite", bool(non_finite)),
                ("not_all_zero", not any(_finite(n) and n > 0 for n in in_window)),
                ("no_spike", bool(spikes)),
            )
            if bad
        ]
        record(
            "grad_norm",
            FAIL if failed else PASS,
            on_mean=mean(in_window, 5),
            off_mean=mean(baseline, 5),
            off_median=round(median, 5),
            on_max=round(worst, 5) if _finite(worst) else str(worst),
            on_max_over_off_median=round(worst / median, 3) if _finite(worst) else None,
            non_finite_steps=non_finite,
            spike_steps=spikes,
            spikes_checked_on="every step the AKLR-on arm ran",
            zero_steps=[r["step"] for r in on["per_step"] if r.get("grad_norm") == 0],
            steps_run=len(every),
            failed=failed,
            limits={"spike_over_off_median_max": args.max_grad_spike},
        )

    # policy entropy: not collapsed against the off arm
    if _logged(on, "policy_entropy", window) or _logged(off, "policy_entropy", window):
        on_v, off_v = both("policy_entropy", 6)
        ratio = round(on_v / off_v, 4) if on_v is not None and off_v else None
        record(
            "policy_entropy",
            PASS if ratio is not None and ratio >= args.min_entropy_ratio else FAIL,
            on=on_v,
            off=off_v,
            on_over_off=ratio,
            limits={"on_over_off_min": args.min_entropy_ratio},
        )
    else:
        record(
            "policy_entropy",
            NOT_LOGGED,
            note="Miles writes train/entropy_loss = 0.0 unless the loss computes the entropy (entropy_coef 0 "
            "here); an entropy collapse is seen only through mean_response_len and the truncated ratio",
        )

    # response length: within a band of the off arm
    on_v, off_v = both("mean_response_len", 1)
    if on_v is None or not off_v:
        record("mean_response_len", FAIL, error="rollout/response_len/mean is not in the log of an arm")
    else:
        drift = round(on_v / off_v - 1.0, 4)
        record(
            "mean_response_len",
            PASS if abs(drift) <= args.max_response_len_drift else FAIL,
            on=on_v,
            off=off_v,
            on_over_off_minus_1=drift,
            truncated_ratio=dict(zip(("on", "off"), both("truncated_ratio", 4))),
            limits={"abs_drift_max": args.max_response_len_drift},
        )

    # raw reward: observed; a collapse raises an alarm and blocks nothing
    on_v, off_v = both("raw_reward", 5)
    if on_v is None or off_v is None:
        record("raw_reward", NOT_LOGGED)
    else:
        collapsed = off_v > 0 and on_v < args.min_reward_ratio * off_v
        record(
            "raw_reward",
            ALARM if collapsed else PASS,
            on=on_v,
            off=off_v,
            on_over_off=round(on_v / off_v, 4) if off_v > 0 else None,
            soft=True,
            limits={"alarm_below_on_over_off": args.min_reward_ratio},
            note="soft: the reward of a few steps is too noisy to gate on; a collapse only raises an alarm",
        )

    failed = sorted(name for name, m in metrics.items() if m["status"] == FAIL)
    return {
        "pass": bool(window) and not failed,
        "positioning": POSITIONING,
        "window_steps": window,
        "metrics": metrics,
        "failed": failed,
        "not_logged": sorted(name for name, m in metrics.items() if m["status"] == NOT_LOGGED),
        "alarms": sorted(name for name, m in metrics.items() if m["status"] == ALARM),
        **({} if window else {"error": "no step at or after skip_first ran in both arms"}),
    }


# ------------------------------------------------------------------ throughput, memory, rollout gain


def arm_steady(run: dict | None, steps: list[int], num_gpus: int, default_batch: int) -> dict:
    """One arm on the common legal steady steps: the step time and its parts, and the tokens trained per GPU-second
    (all response tokens of those steps over all their wall time, on every GPU of the node)."""
    wanted = set(steps)
    rows = [r for r in (run or {}).get("per_step", []) if r["step"] in wanted]
    tokens = [
        (r.get("num_training_samples") or default_batch) * r["mean_response_len"]
        for r in rows
        if r.get("mean_response_len") is not None and r.get("step_time_s") is not None
    ]
    wall = sum(r["step_time_s"] for r in rows if r.get("step_time_s") is not None)
    complete = bool(rows) and len(tokens) == len(rows) and wall > 0
    return {
        "global_step_time_mean_s": mean(r.get("step_time_s") for r in rows),
        "rollout_wait_s": mean(r.get("rollout_s") for r in rows),
        "actor_update_s": mean(r.get("actor_s") for r in rows),
        "ref_logprob_s": mean(r.get("ref_logprob_s") for r in rows),
        "weight_sync_s": mean(r.get("weight_sync_s") for r in rows),
        "mean_response_len": mean((r.get("mean_response_len") for r in rows), 1),
        "e2e_effective_tok_per_gpu_s": round(sum(tokens) / (wall * num_gpus), 1) if complete else None,
        "per_step_tok_per_gpu_s": [round(t / (r["step_time_s"] * num_gpus), 1) for t, r in zip(tokens, rows)]
        if complete
        else [],
    }


def e2e_no_regression(steady: dict, args) -> dict:
    on, off = steady["on"]["e2e_effective_tok_per_gpu_s"], steady["off"]["e2e_effective_tok_per_gpu_s"]
    if on is None or not off:
        return {
            "pass": False,
            "status": "NOT_JUDGED",
            "error": "no common legal steady steps to measure on",
            "on": on,
            "off": off,
        }
    delta = round((on / off - 1.0) * 100.0, 2)

    def spread(values):
        return (
            round(statistics.stdev(values) / statistics.mean(values) * 100.0, 2) if len(values) > 1 else None
        )

    return {
        "pass": delta >= -args.max_e2e_regression_pct,
        "status": PASS if delta >= -args.max_e2e_regression_pct else FAIL,
        "on": on,
        "off": off,
        "delta_pct": delta,
        "limits": {"delta_pct_min": -args.max_e2e_regression_pct},
        # how far single steps of one arm scatter: the context a delta of a few percent is read in
        "step_to_step_cv_pct": {arm: spread(steady[arm]["per_step_tok_per_gpu_s"]) for arm in ("off", "on")},
    }


def rollout_peak_hbm(runs: dict, args) -> dict:
    def stat(run, key):
        return ((run or {}).get("train_metrics") or {}).get(key)

    key = "rollout_peak_hbm_gib" if args.hbm_stat == "peak" else "rollout_p95_hbm_gib"
    on, off = stat(runs["on"], key), stat(runs["off"], key)
    detail = {
        "stat": args.hbm_stat,
        "peak_gib": {arm: stat(run, "rollout_peak_hbm_gib") for arm, run in runs.items()},
        "p95_gib": {arm: stat(run, "rollout_p95_hbm_gib") for arm, run in runs.items()},
        "sample_period_s": {arm: stat(run, "hbm_sample_period_s") for arm, run in runs.items()},
        "limits": {"on_minus_off_max_gib": args.max_rollout_hbm_delta_gib},
    }
    sampled = {
        arm: any(v is not None for v in (detail["peak_gib"][arm], detail["p95_gib"][arm])) for arm in runs
    }
    if not any(sampled.values()):
        return {
            "pass": True,
            "status": "NO_MEM_DATA",
            **detail,
            "note": "run JSONs without memory samples (no --mem-csv): the memory bound is not checked",
        }
    if not all(sampled.values()):
        return {
            "pass": False,
            "status": FAIL,
            "on": on,
            "off": off,
            **detail,
            "error": "one arm has memory samples and the other has none: the bound cannot be checked",
        }
    if on is None or off is None:
        # samples, and not the statistic asked for (a run JSON parsed before it was written): not "no data"
        return {
            "pass": False,
            "status": FAIL,
            "on": on,
            "off": off,
            **detail,
            "error": f"the runs have memory samples and no {args.hbm_stat} of them in both arms: parse the "
            "logs again (profilers/parse_baseline_logs.py), or name the statistic they have (--hbm-stat)",
        }
    delta = round(on - off, 2)
    ok = delta <= args.max_rollout_hbm_delta_gib
    return {
        "pass": ok,
        "status": PASS if ok else FAIL,
        "on": on,
        "off": off,
        "on_minus_off_gib": delta,
        **detail,
    }


SWEEP_VERDICT_VERSION = 2  # gates/sweep_verdict.py VERDICT_VERSION: the format this gate reads


def ruler_a(path: str | None) -> dict:
    """What the calibrated one-card sweep concluded, read as the contract gates/sweep_verdict.py writes, and held
    to it point by point.

    GAIN_CONFIRMED only for a verdict of the current format that is final, was judged with the gate's one re-test,
    passed, and whose every point of every comparison (aa apart) is itself GAIN_CONFIRMED in the file. REGRESSION
    and INCONCLUSIVE for the final verdicts of those names (a waiver does not make an INCONCLUSIVE one a gain).
    NOT_FINAL for a verdict that still asks for its re-test. UNREADABLE for a file of another format (one written
    before `verdict_version`: a "pass" of that time could have points still open), for one that is invalid or of
    an A/A run alone, and for one whose summary is not what its points say. NOT_FINAL and UNREADABLE fail the
    gate: a ruler handed to it must have been read to the end."""
    if not path:
        return {"state": "NOT_PROVIDED"}
    try:
        sweep = json.loads(Path(path).read_text())
        if sweep.get("gate") != "sweep_verdict":
            raise ValueError(f"gate {sweep.get('gate')!r} is not sweep_verdict")
        if sweep.get("verdict_version") != SWEEP_VERDICT_VERSION:
            raise ValueError(
                f"verdict_version {sweep.get('verdict_version')!r}, this gate reads {SWEEP_VERDICT_VERSION}: a file of "
                "another format is judged again with gates/sweep_verdict.py, not taken at its word"
            )
        outcome, needs_retest, passed = sweep["outcome"], sweep["needs_retest"], sweep["pass"]
        unresolved, gate_grade = sweep["unresolved_points"], sweep["gate_grade"]
        retests_done, max_retests = sweep["retests_done"], sweep["max_retests"]
        protocols = (sweep["protocol_id"], sweep["calibration_protocol_id"])
        comparisons = [
            {
                "role": c["role"],
                "reference": c.get("reference"),
                "candidate": c.get("candidate"),
                "overall": c["overall"],
                "states": {name: point["state"] for name, point in c["points"].items()},
            }
            for c in sweep["comparisons"]
        ]
        if not isinstance(unresolved, list):
            raise TypeError("unresolved_points is not a list")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {"state": "UNREADABLE", "path": str(path), "error": repr(error)}
    gating = [c for c in comparisons if c["role"] != "aa"]
    overalls = {c["overall"] for c in gating}

    def by_points(states: dict) -> str:
        values = set(states.values())
        if "REGRESSION" in values:
            return "REGRESSION"
        if "INVALID" in values or not values:
            return "INVALID"
        return "GAIN_CONFIRMED" if values == {"GAIN_CONFIRMED"} else "INCONCLUSIVE"

    open_points = sorted(
        (c["role"], name) for c in gating for name, state in c["states"].items() if state == "INCONCLUSIVE"
    )
    listed = sorted((u.get("role"), u.get("point")) for u in unresolved if isinstance(u, dict))
    contradictions = [
        text for text, wrong in (
            ("pass is not what the outcome says", passed is not (outcome == "pass")),
            ("needs_retest is not what the outcome says", needs_retest is not (outcome == "retest")),
            ("a comparison's overall is not what its points say", any(c["overall"] != by_points(c["states"]) for c in gating)),
            ("unresolved_points are not the INCONCLUSIVE points of the comparisons",
             outcome in ("pass", "inconclusive", "retest") and listed != open_points),
            ("a pass with a comparison that is not GAIN_CONFIRMED", outcome == "pass" and overalls != {"GAIN_CONFIRMED"}),
            ("a pass with points unresolved", outcome == "pass" and bool(unresolved or open_points)),
            ("a regression no comparison shows",
             outcome == "regression" and "REGRESSION" not in overalls),
            ("a comparison regressed and the outcome is not regression (or its re-test)",
             "REGRESSION" in overalls and outcome not in ("regression", "retest")),
            ("an inconclusive outcome with no point unresolved", outcome == "inconclusive" and not unresolved),
        ) if wrong
    ]  # fmt: skip
    # checked here as well as where the file was written: more than the one re-test, another re-test count, or a
    # calibration of another protocol than the run's make an analysis, whatever the file calls itself
    not_gate = [text for text, wrong in (
        (f"{retests_done} re-tests in the file: the gate allows one", not isinstance(retests_done, int) or retests_done > 1),
        (f"judged with max_retests {max_retests}", max_retests != 1),
        (f"the run's protocol {protocols[0]} is not the calibration's {protocols[1]}",
         protocols[0] is None or protocols[0] != protocols[1] or bool(sweep.get("protocol_mismatch_allowed"))),
        ("gate_grade is not true", gate_grade is not True),
    ) if wrong]  # fmt: skip
    if contradictions:
        state, error = "UNREADABLE", f"the verdict contradicts itself: {contradictions}"
    elif not_gate and outcome != "invalid":
        state, error = "UNREADABLE", f"not a verdict of the gate, an analysis at most: {not_gate}"
    elif outcome == "pass":
        state, error = "GAIN_CONFIRMED", None
    elif outcome == "regression":
        state, error = "REGRESSION", None
    elif outcome == "inconclusive":
        state, error = "INCONCLUSIVE", None
    elif outcome == "retest":
        state, error = "NOT_FINAL", "the verdict still asks for its re-test: judge it to the end first"
    else:  # invalid, aa_only, or a name this gate does not know
        state, error = "UNREADABLE", f"outcome {outcome!r} is not a verdict about a change"
    return {
        "state": state,
        "path": str(path),
        "outcome": outcome,
        "needs_retest": needs_retest,
        "waived": bool(sweep.get("waived")),
        "judged_on": sorted({c["role"] for c in gating}),
        "comparisons": [
            {k: c[k] for k in ("role", "reference", "candidate", "overall")} for c in comparisons
        ],
        "unresolved_points": len(unresolved),
        "sweep_pass": passed,
        **({"error": error} if error else {}),
    }


def rollout_net_gain(
    regime: str | None, active: dict, steady: dict, e2e: dict, sweep: dict, args, steady_ok: bool = True
) -> dict:
    """Check 8: whether the change made rollout faster, by the ruler the regime and the instrumentation allow.

    The degrade to ruler A is for a log that does not carry the generation-side fields (NOT_INSTRUMENTED). Fields
    that are there and do not add up (a pause longer than the window, a negative count, an AKLR-off arm with no
    throughput to compare with) are INVALID: nothing is confirmed on them, and the check fails."""
    statuses = {arm: a["status"] for arm, a in active.items()}
    invalid = {
        arm: a.get("error", "the generation-side fields do not add up")
        for arm, a in active.items()
        if a["status"] == "INVALID"
    }
    instrumented = all(status == "MEASURED" for status in statuses.values())
    if instrumented and not (
        _finite(active["off"]["value"]) and active["off"]["value"] > 0 and _finite(active["on"]["value"])
    ):
        invalid["off"] = (
            f"Rollout Active of the AKLR-off arm is {active['off']['value']}: no baseline to compare with"
        )
    wait = {arm: steady[arm]["rollout_wait_s"] for arm in ("off", "on")}
    e2e_delta = e2e.get("delta_pct")
    result = {
        "regime": regime,
        "rollout_active_status": "INVALID" if invalid else "MEASURED" if instrumented else NOT_INSTRUMENTED,
        "rollout_active_status_by_arm": statuses,
        "ruler_a": sweep,
        "e2e_delta_pct": e2e_delta,
        "exposed_rollout_wait_s": wait,
    }
    if regime is None:
        state, basis = "NOT_JUDGED", "no common legal steady steps"
    elif invalid:
        state, basis = (
            "INVALID_INSTRUMENTATION",
            f"the generation-side fields are logged and not valid: {invalid}",
        )
    elif sweep["state"] in ("REGRESSION", "UNREADABLE", "NOT_FINAL"):
        state, basis = ("REGRESSION" if sweep["state"] == "REGRESSION" else "NOT_JUDGED"), "ruler A"
    elif regime == TRAIN_BOUND:
        basis = (
            "ruler A alone (train_bound in both arms: the step time is capped by training, so ruler B shows no "
            "rollout gain; it only has to hold E2E tok/GPU/s and the convergence screen)"
        )
        state = {"GAIN_CONFIRMED": "GAIN_CONFIRMED", "INCONCLUSIVE": "NOT_CONFIRMED"}.get(
            sweep["state"], "NOT_JUDGED"
        )
    elif instrumented:
        basis = f"Rollout Active tok/GPU/s and E2E tok/GPU/s both above the AKLR-off arm ({regime})"
        gain = active["on"]["value"] > active["off"]["value"] and e2e_delta is not None and e2e_delta > 0
        state = "GAIN_CONFIRMED" if gain else "NOT_CONFIRMED"
        result["rollout_active_delta_pct"] = round(
            (active["on"]["value"] / active["off"]["value"] - 1) * 100, 2
        )
    else:
        basis = (
            f"degraded ({regime}, Rollout Active NOT_INSTRUMENTED): ruler A confirms a gain, E2E tok/GPU/s "
            "is above the AKLR-off arm and the exposed rollout wait is below it"
        )
        if sweep["state"] == "NOT_PROVIDED":
            state = "NOT_JUDGED"
        else:
            joint = (
                sweep["state"] == "GAIN_CONFIRMED"
                and e2e_delta is not None
                and e2e_delta > 0
                and None not in wait.values()
                and wait["on"] < wait["off"]
            )
            state = "GAIN_CONFIRMED" if joint else "NOT_CONFIRMED"
    unreadable = sweep["state"] in ("UNREADABLE", "NOT_FINAL")
    # short of steady steps, a gain is not required of what there is: check 5 carries the outcome (a top-up, or
    # its end), and the topped-up pair is judged here again
    ok = (
        state not in ("REGRESSION", "INVALID_INSTRUMENTATION")
        and not unreadable
        and (not args.require_rollout_gain or state == "GAIN_CONFIRMED" or regime is None or not steady_ok)
    )
    return {
        "pass": ok,
        "state": state,
        "basis": basis,
        "gain_required": bool(args.require_rollout_gain),
        **result,
    }


# ------------------------------------------------------------------ the verdict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--logs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--off-id", required=True)
    parser.add_argument("--on-id", required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--skip-first", type=int, default=3)
    parser.add_argument("--rc-off", type=int, default=0)
    parser.add_argument("--rc-on", type=int, default=0)
    parser.add_argument("--parse-rc-off", type=int, default=0, help="exit code of the off arm's log parser")
    parser.add_argument("--parse-rc-on", type=int, default=0)
    parser.add_argument("--out-json", default=None, help="default: <out>/g3_e2e_ab.json")
    parser.add_argument(
        "--off-run-name", default="g3_aklr_off", help="the off arm's log is <logs>/<name>.log"
    )
    parser.add_argument("--on-run-name", default="g3_aklr_on")
    steady = parser.add_argument_group("steady state")
    steady.add_argument("--backlog-rollout-s", type=float, default=BACKLOG_ROLLOUT_S)
    steady.add_argument("--min-steady-steps", type=int, default=MIN_STEADY_STEPS)
    steady.add_argument("--topup-steps", type=int, default=TOPUP_STEPS)
    steady.add_argument("--max-steps", type=int, default=MAX_STEPS)
    steady.add_argument("--fixed-length", action="store_true",
                        help="the pair is run once at --steps and never topped up (the daily pair): --max-steps may "
                        "then be above the %d of a pair with a top-up, and too few steady steps are "
                        "INSUFFICIENT_STEADY_STEPS" % MAX_STEPS)  # fmt: skip
    steady.add_argument(
        "--topup-done",
        action="store_true",
        help="these runs are the first pair continued by its one top-up (--steps is the arm's total): "
        "no second one",
    )
    steady.add_argument("--buffer-capacity-groups", type=int, default=BUFFER_CAPACITY_GROUPS)
    steady.add_argument("--rollout-batch-groups", type=int, default=ROLLOUT_BATCH_GROUPS)
    steady.add_argument("--train-bound-min-run", type=int, default=TRAIN_BOUND_MIN_RUN)
    screen = parser.add_argument_group("convergence-risk screen")
    screen.add_argument("--max-abs-diff", type=float, default=MAX_ABS_DIFF)
    screen.add_argument("--max-abs-diff-delta", type=float, default=MAX_ABS_DIFF_DELTA)
    screen.add_argument("--max-kl", type=float, default=MAX_KL)
    screen.add_argument("--max-kl-ratio", type=float, default=MAX_KL_RATIO)
    screen.add_argument("--max-kl-trend", type=float, default=MAX_KL_TREND)
    screen.add_argument("--max-tis-clip-delta", type=float, default=MAX_TIS_CLIP_DELTA)
    screen.add_argument("--max-grad-spike", type=float, default=MAX_GRAD_SPIKE)
    screen.add_argument("--min-entropy-ratio", type=float, default=MIN_ENTROPY_RATIO)
    screen.add_argument("--max-response-len-drift", type=float, default=MAX_RESPONSE_LEN_DRIFT)
    screen.add_argument("--min-reward-ratio", type=float, default=MIN_REWARD_RATIO)
    perf = parser.add_argument_group("throughput, memory, rollout gain")
    perf.add_argument("--max-e2e-regression-pct", type=float, default=MAX_E2E_REGRESSION_PCT)
    perf.add_argument("--max-rollout-hbm-delta-gib", type=float, default=MAX_ROLLOUT_HBM_DELTA_GIB)
    perf.add_argument(
        "--hbm-stat",
        choices=("p95", "peak"),
        default="p95",
        help="what the memory bound compares: the 95th percentile of the samples (default), or the "
        "highest sample",
    )
    perf.add_argument("--num-gpus", type=int, default=8)
    perf.add_argument("--n-rollout-gpus", type=int, default=4)
    perf.add_argument("--sweep-verdict", default=None, help="ruler A: the JSON gates/sweep_verdict.py wrote")
    daily = parser.add_argument_group(
        "the daily pair's mechanism and convergence checks (gates/daily_checks.py)"
    )
    daily.add_argument(
        "--expect-weight-epochs",
        type=int,
        default=None,
        help="check 3: every engine logged the weight epochs 1..N (a run of S steps makes S + 1)",
    )
    daily.add_argument(
        "--expect-weight-update-equal",
        action="store_true",
        help="check 9: both arms ran with --check-weight-update-equal, compared, and no tensor was unequal",
    )
    daily.add_argument(
        "--expect-r3-guard",
        action="store_true",
        help="check 10: the AKLR-on arm hooked no select_experts and served no whole MoE block",
    )
    daily.add_argument("--eval-scores-off", default=None, help="check 11: the AKLR-off arm's eval score file")
    daily.add_argument(
        "--eval-problems",
        type=int,
        default=None,
        help="check 11: the problems of the eval set each arm must have scored",
    )
    daily.add_argument("--eval-scores-on", default=None)
    daily.add_argument(
        "--eval-dataset", default=None, help="the dataset of the score files that is compared (default: all)"
    )
    daily.add_argument(
        "--eval-delta", type=float, default=0.05, help="the loss of eval accuracy that matters"
    )
    daily.add_argument(
        "--tail-window",
        type=int,
        default=0,
        help="check 12: compare the mean raw reward and KL loss of the last N steps (0: not checked)",
    )
    daily.add_argument("--tail-reward-delta", type=float, default=0.05)
    daily.add_argument("--tail-kl-loss-ratio", type=float, default=1.5)
    perf.add_argument(
        "--require-rollout-gain",
        action="store_true",
        help="a change that claims a rollout speed-up: fail unless the gain is confirmed",
    )
    return parser


def verdict(args) -> dict:
    # a pair with a top-up is capped at MAX_STEPS; a pair of a fixed length (the daily one) at what it is told
    cap = max(args.max_steps, args.steps) if args.fixed_length else MAX_STEPS
    if args.topup_steps > TOPUP_STEPS or args.max_steps > cap or not 1 <= args.steps <= cap:
        raise SystemExit(
            f"g3_verdict: a top-up adds at most {TOPUP_STEPS} steps and an arm runs at most "
            f"{cap} in all (--steps {args.steps}, --topup-steps {args.topup_steps}, "
            f"--max-steps {args.max_steps})"
        )
    if args.fixed_length:
        args.max_steps, args.topup_done = cap, True
    logs, out, steps, skip = Path(args.logs), Path(args.out), args.steps, args.skip_first
    log_of = {"off": logs / f"{args.off_run_name}.log", "on": logs / f"{args.on_run_name}.log"}
    evidence = {arm: read_evidence(path) for arm, path in log_of.items()}
    engines = {arm: engine_health(path) for arm, path in log_of.items()}
    runs = {}
    for arm, run_id in (("off", args.off_id), ("on", args.on_id)):
        path = out / f"{run_id}.json"
        runs[arm] = json.loads(path.read_text()) if path.exists() else None

    checks = {}

    def check(name, passed, **detail):
        checks[name] = {"pass": bool(passed), **detail}

    done = {arm: len((run or {}).get("per_step", [])) for arm, run in runs.items()}
    check(
        "1_both_runs_finished",
        args.rc_off == 0
        and args.rc_on == 0
        and args.parse_rc_off == 0
        and args.parse_rc_on == 0
        and all(steps <= n <= cap for n in done.values()),  # what was run, not only what was asked for
        max_steps_an_arm=cap,
        exit_codes={"off": args.rc_off, "on": args.rc_on},
        parser_exit_codes={"off": args.parse_rc_off, "on": args.parse_rc_on},
        steps_parsed=done,
        steps_wanted=steps,
    )
    on, off = evidence["on"], evidence["off"]
    check(
        "2_aklr_hooked_and_traced",
        # traced at route level (AKLR_TRACE=plugin or all) or at op level (op: it prints no route line)
        on["hooks"] > 0
        and (len(on["plugin_trace"]) > 0 or len(on["op_trace"]) > 0)
        and off["hook_lines"] == 0,
        hooks=on["hooks"],
        trace_levels=[
            level for level, found in (("route", on["plugin_trace"]), ("op", on["op_trace"])) if found
        ],
        processes_that_logged_hooks=on["hook_lines"],
        routes_outside_version_policy=on["routes_outside_version_policy"],
        traced_targets={t: {r: v for r, v in d.items()} for t, d in on["plugin_trace"].items()},
        routes_served=on["routes_served"],
        ops_served=on["ops_served"],
        aklr_off_hook_lines=off["hook_lines"],
    )
    epochs = on["weight_epochs"]
    loaders = sorted({e["with_weight_loader"] for e in epochs})
    per_epoch: dict[int, int] = {}
    for e in epochs:
        per_epoch[e["epoch"]] = per_epoch.get(e["epoch"], 0) + 1
    check(
        "3_weight_epochs_and_no_traceback",
        bool(epochs)
        and max(per_epoch) >= steps - 1
        and len(set(per_epoch.values())) == 1
        and len(loaders) == 1
        and loaders[0] > 0
        and on["failure_lines"] == 0
        and off["failure_lines"] == 0
        # the daily pair: every epoch from the first sync to the one after the last step, by every engine
        and (
            args.expect_weight_epochs is None
            or (
                set(range(1, args.expect_weight_epochs + 1)) <= set(per_epoch)
                and set(per_epoch.values()) == {args.n_rollout_gpus}
            )
        ),
        expected_epochs=args.expect_weight_epochs,
        last_epoch=max(per_epoch, default=0),
        engines_per_epoch=sorted(set(per_epoch.values())),
        parameters_with_weight_loader=loaders,
        callbacks=sorted({e["callbacks"] for e in epochs}),
        failure_lines={"on": on["failure_lines"], "off": off["failure_lines"]},
        tolerated_warnings={"on": on["tolerated_warnings"], "off": off["tolerated_warnings"]},
    )

    def ran(run):
        return {r["step"] for r in (run or {}).get("per_step", []) if r["step"] >= skip}

    window = sorted(ran(runs["off"]) & ran(runs["on"]))
    if runs["on"] is None or runs["off"] is None:
        checks["4_convergence_risk_screen"] = {
            "pass": False,
            "positioning": POSITIONING,
            "error": "a run did not parse: no run JSON",
        }
    else:
        checks["4_convergence_risk_screen"] = convergence_screen(runs, window, args)

    texts = {
        arm: (path.read_text(errors="replace") if path.is_file() else "") for arm, path in log_of.items()
    }
    evals = {arm: daily_checks.eval_timing(text) for arm, text in texts.items()}
    args.eval_delayed = {arm: daily_checks.delayed_steps(found, done[arm]) for arm, found in evals.items()}
    checks["5_steady_state"] = state = steady_state(runs, args)
    common = state["common_legal_steady_steps"]
    batch = ((runs["on"] or {}).get("config") or {}).get("global_batch_size") or 128
    steady = {arm: arm_steady(run, common, args.num_gpus, batch) for arm, run in runs.items()}
    checks["6_e2e_no_regression"] = e2e = e2e_no_regression(steady, args)
    if not common:
        # with no steady step there is nothing to measure: check 5 carries the outcome, not a failure here
        e2e["pass"] = True
    checks["7_rollout_peak_hbm"] = rollout_peak_hbm(runs, args)
    active = {
        arm: rollout_active((run or {}).get("per_step", []), common, args.n_rollout_gpus)
        for arm, run in runs.items()
    }
    checks["8_rollout_net_gain"] = rollout_net_gain(
        state["regime"], active, steady, e2e, ruler_a(args.sweep_verdict), args, steady_ok=state["pass"]
    )

    if args.expect_weight_update_equal:
        equal = {
            arm: daily_checks.weight_update_equal(text, engines=args.n_rollout_gpus)
            for arm, text in texts.items()
        }
        check("9_weight_update_equal", all(e["pass"] for e in equal.values()), **equal)
    if args.expect_r3_guard:
        guard = verify_target_served.r3_guard(texts["on"])
        check("10_r3_route_guard", guard["pass"], **{k: v for k, v in guard.items() if k != "pass"})
    if args.eval_scores_off or args.eval_scores_on:
        final = daily_checks.final_eval({"off": args.eval_scores_off, "on": args.eval_scores_on}, steps=steps,
                                        delta=args.eval_delta, dataset=args.eval_dataset,
                                        expect_problems=args.eval_problems)  # fmt: skip
        for arm, found in evals.items():  # how long the eval held each arm's engines, beside its scores
            if final["arms"].get(arm) is not None:
                final["arms"][arm]["eval_wall_s"] = next((e["wall_s"] for e in reversed(found)
                                                          if e["rollout_id"] == final["arms"][arm]["rollout_id"]), None)  # fmt: skip
        checks["11_final_eval"] = final
    if args.tail_window:
        checks["12_tail_window"] = daily_checks.tail_window(
            runs, steps=steps, window=args.tail_window, reward_delta=args.tail_reward_delta,
            kl_loss_ratio=args.tail_kl_loss_ratio)  # fmt: skip

    failed = sorted(name for name, c in checks.items() if not c["pass"] and name != "5_steady_state")
    if failed:
        outcome = FAIL
    elif not state["pass"]:
        outcome = state["state"]
    else:
        outcome = PASS

    def window_of(run):
        if run is None:
            return None
        keys = (
            "num_steady_steps",
            "global_step_time_mean_s",
            "global_step_time_median_s",
            "rollout_s",
            "actor_update_s",
            "ref_logprob_s",
            "weight_sync_s",
            "e2e_effective_tok_per_gpu_s",
            "bottleneck",
        )
        return {k: run["step_time_breakdown"].get(k) for k in keys}

    return {
        "gate": "G3_e2e_ab",
        "state": outcome,
        "pass": outcome == PASS,
        "exit_code": EXIT_CODES[outcome],
        "failed_checks": failed,
        "regime": state["regime"],
        "convergence_screen_positioning": POSITIONING,
        "checks": checks,
        "health": {
            "engine_startup_s": {arm: e["engine_startup_s"] for arm, e in engines.items()},
            "engines_ready": {arm: e["engines_ready"] for arm, e in engines.items()},
            "freeze_gc_failed_count": {arm: e["freeze_gc_failed_count"] for arm, e in engines.items()},
            "note": "tracked, not gated; freeze_gc_failed_count becomes zero-tolerance once its cause is fixed",
        },
        "rollout_active_tok_per_gpu_s": active,
        "thresholds": {
            k: v
            for k, v in sorted(vars(args).items())
            if k
            not in (
                "logs",
                "out",
                "off_id",
                "on_id",
                "out_json",
                "rc_off",
                "rc_on",
                "eval_delayed",
                "eval_scores_off",
                "eval_scores_on",
            )
        },
        "runs": {"off": args.off_id, "on": args.on_id},
        "reported_not_gated": {
            # when each arm's evals ran and what they held the engines for: never inside a steady step
            "evals": evals,
            "gate_window": {"off": window_of(runs["off"]), "on": window_of(runs["on"])},
            "common_legal_steady_steps": {"steps": common, **steady},
            # the name this block had before the regimes were told apart
            "steps_without_backlog_in_either_arm": {"steps": common, **steady},
            "backlog_steps_in_gate_window": {
                arm: [s for s in info["backlog_steps"] if s >= skip] for arm, info in state["arms"].items()
            },
        },
        "evidence": evidence,
    }


def main() -> int:
    args = build_parser().parse_args()
    result = verdict(args)
    write_json(args.out_json or Path(args.out) / "g3_e2e_ab.json", result)
    print(
        json.dumps(
            {
                "gate": "G3",
                "state": result["state"],
                "pass": result["pass"],
                "regime": result["regime"],
                "checks": {k: v["pass"] for k, v in result["checks"].items()},
                "screen": POSITIONING.split(":")[0],
            }
        )
    )
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
