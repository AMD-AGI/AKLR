#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The verdict on a Fully-Async 4+4 pair (AKLR off, then on, one node), from the run JSONs under --out
(profilers/parse_baseline_logs.py) and the runs' logs under --logs. run_daily.py calls it in the job.

    PASS                       exit 0  every check holds
    FAIL                       exit 1  a check failed
    INSUFFICIENT_STEADY_STEPS  exit 4  nothing else failed, but the arms share too few steady steps to be compared

  1-3  Both runs finished; the AKLR-on engines hooked and traced, the AKLR-off ones did not; every weight update moved
       AKLR's weight epoch in every engine (1..N with --expect-weight-epochs); no log has a traceback.
  4    Convergence-risk screen over the steps from --skip-first on: each metric against a red line and against the
       AKLR-off arm. raw_reward only raises an alarm. The entropy and the importance ratio are not screened: Miles does
       not log them with this recipe.
  5    Steady state: at least --min-steady-steps steps that are steady in both arms (classify_arm).
  6    E2E tok/GPU/s on those steps is not more than MAX_E2E_REGRESSION_PCT below the AKLR-off arm.
  7    Rollout HBM is not more than --max-rollout-hbm-delta-gib above it (when the runs have memory samples).
  8    Rollout net gain: reported. Only a regression the rollout sweep found (--sweep-verdict) fails it.
  9    --expect-weight-update-equal: every engine compared every tensor after the first sync, none was unequal.
  10   --expect-routing-replay-guard: no select_experts hooked and no whole MoE block served, so routing replay sees every token.
  11   --eval-scores-*: the fixed eval after the last step, problem by problem, within --eval-delta.
  12   --tail-window: the mean raw reward and KL loss of the last steps, within a tolerance.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import read_json, write_json

from rl_e2e.gates import daily_checks
from rl_e2e.gates.gate_common import read_evidence
from rl_e2e.gates.sweep_verdict import GAIN, INCONCLUSIVE, REGRESSION
from rl_e2e.gates.verify_target_served import routing_replay_guard
from rl_e2e.profilers.parse_baseline_logs import engine_health

PASS, FAIL, INSUFFICIENT = "PASS", "FAIL", "INSUFFICIENT_STEADY_STEPS"
EXIT_CODES = {PASS: 0, FAIL: 1, INSUFFICIENT: 4}
COLD_START, BACKLOG, NOT_LOGGED = "cold_start", "cold_start_backlog", "NOT_LOGGED"
ROLLOUT_BOUND, TRAIN_BOUND, READY = "rollout_bound", "train_bound", "steady_batch_ready"
LEGAL = (ROLLOUT_BOUND, TRAIN_BOUND, READY)
POSITIONING = (
    "preliminary risk screening: it catches a shifted policy distribution, a broken gradient or degenerate "
    "generation within the steps run; it does not prove that a 50-100 step run converges as before"
)

NUM_GPUS, ROLLOUT_ENGINES = 8, 4
BACKLOG_ROLLOUT_S = 1.0  # a step whose exposed rollout wait is at most this waited for no rollout
# Miles's buffer holds two batches of 16 groups and blocks the producer when full: 16 left after a step took its
# batch means it was full
BUFFER_FULL_GROUPS = 16
TRAIN_BOUND_MIN_RUN = 3
MAX_ABS_DIFF_DELTA = 0.0010
MAX_KL_RATIO, MAX_KL_TREND = 1.25, 1.5
KL_FIRST, KL_SECOND = (
    range(3, 7),
    range(7, 12),
)  # the trend's windows, by step number: not moved by --skip-first
MAX_GRAD_SPIKE = 5.0
MAX_RESPONSE_LEN_DRIFT = 0.15
MIN_REWARD_RATIO = 0.5
MAX_E2E_REGRESSION_PCT = 3.0


def mean(values, digits: int) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), digits) if values else None


def series(run: dict, key: str, steps) -> list[float]:
    return [r[key] for r in run["per_step"] if r["step"] in steps and r.get(key) is not None]


# ------------------------------------------------------------------ steady state


def classify_arm(per_step: list[dict], *, skip: int) -> dict:
    """What kind of step each step of an arm is, from the exposed wait and the buffer depth Miles logs.

      cold_start           step 0
      rollout_bound        the step waited for the engines
      train_bound          in a run of steps that did not wait and found the buffer full, TRAIN_BOUND_MIN_RUN of them
                           at or after `skip`: the engines out-produce the trainer
      steady_batch_ready   did not wait, after some step has: its batch was produced since the buffer was empty
      cold_start_backlog   did not wait, before any step has: it trained on what the engines produced while step 0
                           compiled and loaded, and is short for that reason alone

    The arm's legal steady steps are those of the middle three kinds at or after `skip`. A log that lacks the wait of
    a step has none: nothing says which steps waited."""
    rows = {r["step"]: r for r in per_step if r.get("step_time_s") is not None}
    later = sorted(step for step in rows if step > 0)
    wait_logged = all(rows[s].get("rollout_s") is not None for s in later)
    waited = [s for s in later if (rows[s].get("rollout_s") or 0) > BACKLOG_ROLLOUT_S]
    full = [s for s in later if s not in waited and (rows[s].get("queue_size") or 0) >= BUFFER_FULL_GROUPS]
    train_bound: set[int] = set()
    for _, group in itertools.groupby(
        enumerate(full), key=lambda pair: pair[1] - pair[0]
    ):  # consecutive steps
        run = [step for _, step in group]
        if sum(step >= skip for step in run) >= TRAIN_BOUND_MIN_RUN:
            train_bound |= set(run)

    def kind(step: int) -> str:
        if step == 0:
            return COLD_START
        if not wait_logged:
            return NOT_LOGGED
        if step in waited:
            return ROLLOUT_BOUND
        if step in train_bound:
            return TRAIN_BOUND
        return READY if waited and step > waited[0] else BACKLOG

    classes = {step: kind(step) for step in sorted(rows)}
    return {
        "classes": {str(step): found for step, found in classes.items()},
        "legal_steady_steps": [s for s, found in classes.items() if s >= skip and found in LEGAL],
    }


def regime_of(classes: set[str]) -> str | None:
    """Which side limits the steps of these classes. One train_bound step among others makes them mixed."""
    if not classes:
        return None
    if classes == {TRAIN_BOUND}:
        return TRAIN_BOUND
    return "mixed" if TRAIN_BOUND in classes else ROLLOUT_BOUND


def steady_state(runs: dict, eval_delayed: dict[str, list[int]], *, skip: int, min_steady_steps: int) -> dict:
    """Check 5. A step an eval delayed measures the eval, not the step: it is taken out of both arms."""
    arms = {arm: classify_arm(run["per_step"], skip=skip) for arm, run in runs.items()}
    common = sorted(
        set(arms["off"]["legal_steady_steps"])
        & set(arms["on"]["legal_steady_steps"]) - set(eval_delayed["off"]) - set(eval_delayed["on"])
    )
    kinds = {arm: {info["classes"][str(s)] for s in common} for arm, info in arms.items()}
    for arm, info in arms.items():
        info |= {"eval_delayed_steps": eval_delayed[arm], "regime": regime_of(kinds[arm])}
    return {
        "pass": len(common) >= min_steady_steps,
        "common_legal_steady_steps": common,
        "min_steady_steps": min_steady_steps,
        "regime": regime_of(kinds["off"] | kinds["on"]),
        "arms": arms,
    }


# ------------------------------------------------------------------ convergence-risk screen


def screen_abs_diff(on: dict, off: dict, window: list[int], max_on: float) -> dict:
    on_v, off_v = (mean(series(run, "abs_diff", window), 6) for run in (on, off))
    detail = {"on": on_v, "off": off_v, "limits": {"on_max": max_on, "on_minus_off_max": MAX_ABS_DIFF_DELTA}}
    if on_v is None or off_v is None:
        return {"status": FAIL, **detail}
    delta = round(on_v - off_v, 6)
    ok = on_v <= max_on and delta <= MAX_ABS_DIFF_DELTA
    return {"status": PASS if ok else FAIL, **detail, "on_minus_off": delta}


def screen_kl(on: dict, off: dict, window: list[int], max_on: float) -> dict:
    """The level, the ratio to the off arm, and the trend: steps 7-11, and the steps after them, against steps 3-6."""

    def trend(run: dict, steps) -> float | None:
        first, then = series(run, "train_rollout_kl", KL_FIRST), series(run, "train_rollout_kl", steps)
        if len(first) < len(KL_FIRST) or len(then) < len(steps):
            return None
        base = mean(first, 7)
        return round(mean(then, 7) / base, 4) if base else None

    later = [r["step"] for r in on["per_step"] if r["step"] > KL_SECOND[-1]]
    on_v, off_v = (mean(series(run, "train_rollout_kl", window), 7) for run in (on, off))
    ratio = round(on_v / off_v, 4) if on_v is not None and off_v else None
    second_half = {"on": trend(on, KL_SECOND), "off": trend(off, KL_SECOND)}
    later_steps = {"on": trend(on, later), "off": trend(off, later)} if len(later) >= 2 else None
    # each bound is written so that a value that is missing or not a number fails
    held = {
        "on_max": on_v is not None and on_v <= max_on,
        "on_over_off_max": ratio is not None and ratio <= MAX_KL_RATIO,
        "second_half_over_first_half": second_half["on"] is not None and second_half["on"] < MAX_KL_TREND,
        "later_steps_over_first_half": later_steps is None
        or (later_steps["on"] is not None and later_steps["on"] < MAX_KL_TREND),
    }
    failed = [name for name, ok in held.items() if not ok]
    return {
        "status": FAIL if failed else PASS,
        "on": on_v,
        "off": off_v,
        "on_over_off": ratio,
        "second_half_over_first_half": second_half,
        "later_steps_over_first_half": later_steps,
        "failed": failed,
        "limits": {
            "on_max": max_on,
            "on_over_off_max": MAX_KL_RATIO,
            "second_half_over_first_half_below": MAX_KL_TREND,
        },
    }


def screen_grad_norm(on: dict, off: dict, window: list[int]) -> dict:
    """Finite and without a spike on every step the AKLR-on arm ran, those before the window too, and not zero
    throughout the window. An off arm that gives no reference fails the check instead of switching it off."""
    norms = {r["step"]: r.get("grad_norm") for r in on["per_step"]}
    finite = {step: v for step, v in norms.items() if v is not None and math.isfinite(v)}
    in_window, reference = series(on, "grad_norm", window), series(off, "grad_norm", window)
    median = statistics.median(reference) if reference and all(map(math.isfinite, reference)) else 0.0
    spikes = [step for step, v in finite.items() if v > MAX_GRAD_SPIKE * median] if median > 0 else []
    held = {
        "reference_unavailable": median > 0,
        "finite": bool(norms) and len(finite) == len(norms),
        "not_all_zero": any(v > 0 for v in in_window),
        "no_spike": not spikes,
    }
    failed = [name for name, ok in held.items() if not ok]
    worst = max(finite.values(), default=None)
    return {
        "status": FAIL if failed else PASS,
        "on_mean": mean(in_window, 5),
        "off_mean": mean(reference, 5),
        "off_median": round(median, 5),
        "on_max": worst,
        "on_max_over_off_median": round(worst / median, 3) if worst is not None and median > 0 else None,
        "non_finite_steps": sorted(set(norms) - set(finite)),
        "spike_steps": spikes,
        "failed": failed,
        "limits": {"spike_over_off_median_max": MAX_GRAD_SPIKE},
    }


def screen_response_len(on: dict, off: dict, window: list[int]) -> dict:
    on_v, off_v = (mean(series(run, "mean_response_len", window), 1) for run in (on, off))
    drift = round(on_v / off_v - 1.0, 4) if on_v is not None and off_v else None
    return {
        "status": PASS if drift is not None and abs(drift) <= MAX_RESPONSE_LEN_DRIFT else FAIL,
        "on": on_v,
        "off": off_v,
        "on_over_off_minus_1": drift,
        "truncated_ratio": {
            "on": mean(series(on, "truncated_ratio", window), 4),
            "off": mean(series(off, "truncated_ratio", window), 4),
        },
        "limits": {"abs_drift_max": MAX_RESPONSE_LEN_DRIFT},
    }


def screen_raw_reward(on: dict, off: dict, window: list[int]) -> dict:
    """An alarm, never a failure: check 12 judges the reward, on the last steps, against its own noise."""
    on_v, off_v = (mean(series(run, "raw_reward", window), 5) for run in (on, off))
    detail = {"on": on_v, "off": off_v, "limits": {"alarm_below_on_over_off": MIN_REWARD_RATIO}}
    if on_v is None or off_v is None:
        return {"status": NOT_LOGGED, **detail}
    collapsed = off_v > 0 and on_v < MIN_REWARD_RATIO * off_v
    return {"status": "ALARM" if collapsed else PASS, **detail}


def convergence_screen(runs: dict, *, skip: int, max_abs_diff: float, max_kl: float) -> dict:
    """Check 4, over the steps from `skip` on that both arms ran."""
    on, off = runs["on"], runs["off"]
    window = sorted(
        {r["step"] for r in on["per_step"]} & {r["step"] for r in off["per_step"] if r["step"] >= skip}
    )
    metrics = {
        "abs_diff": screen_abs_diff(on, off, window, max_abs_diff),
        "train_rollout_kl": screen_kl(on, off, window, max_kl),
        "grad_norm": screen_grad_norm(on, off, window),
        "mean_response_len": screen_response_len(on, off, window),
        "raw_reward": screen_raw_reward(on, off, window),
    }
    failed = [name for name, metric in metrics.items() if metric["status"] == FAIL]
    return {
        "pass": not failed,
        "positioning": POSITIONING,
        "window_steps": window,
        "metrics": metrics,
        "failed": failed,
        "alarms": [name for name, metric in metrics.items() if metric["status"] == "ALARM"],
    }


# ------------------------------------------------------------------ throughput, memory, rollout gain


def arm_steady(run: dict, steps: list[int]) -> dict:
    """One arm on the common steady steps: the step time and its parts, and the response tokens trained per second of
    those steps on every GPU of the node."""
    rows = [r for r in run["per_step"] if r["step"] in steps]
    logged = [r for r in rows if r.get("mean_response_len") is not None and r.get("num_training_samples")]
    tokens = [r["num_training_samples"] * r["mean_response_len"] for r in logged]
    complete = bool(rows) and len(logged) == len(rows)
    return {
        "global_step_time_mean_s": mean((r["step_time_s"] for r in rows), 3),
        "rollout_wait_s": mean((r.get("rollout_s") for r in rows), 3),
        "actor_update_s": mean((r.get("actor_s") for r in rows), 3),
        "ref_logprob_s": mean((r.get("ref_logprob_s") for r in rows), 3),
        "weight_sync_s": mean((r.get("weight_sync_s") for r in rows), 3),
        "mean_response_len": mean((r.get("mean_response_len") for r in rows), 1),
        "e2e_effective_tok_per_gpu_s": round(
            sum(tokens) / (sum(r["step_time_s"] for r in rows) * NUM_GPUS), 1
        )
        if complete
        else None,
        "per_step_tok_per_gpu_s": [round(t / (r["step_time_s"] * NUM_GPUS), 1) for t, r in zip(tokens, rows)]
        if complete
        else [],
    }


def e2e_no_regression(steady: dict) -> dict:
    """Check 6. Without a common steady step nothing is judged here: check 5 carries the outcome."""
    on, off = steady["on"]["e2e_effective_tok_per_gpu_s"], steady["off"]["e2e_effective_tok_per_gpu_s"]
    limits = {"delta_pct_min": -MAX_E2E_REGRESSION_PCT}
    if on is None or not off:
        no_steps = steady["on"]["global_step_time_mean_s"] is None
        return {"pass": no_steps, "status": "NOT_JUDGED", "on": on, "off": off, "limits": limits}
    delta = round((on / off - 1.0) * 100.0, 2)
    ok = delta >= -MAX_E2E_REGRESSION_PCT

    def spread(values: list[float]) -> float | None:
        return (
            round(statistics.stdev(values) / statistics.mean(values) * 100.0, 2) if len(values) > 1 else None
        )

    return {
        "pass": ok,
        "status": PASS if ok else FAIL,
        "on": on,
        "off": off,
        "delta_pct": delta,
        "limits": limits,
        # how far single steps of one arm scatter: the context a delta of a few percent is read in
        "step_to_step_cv_pct": {
            arm: spread(found["per_step_tok_per_gpu_s"]) for arm, found in steady.items()
        },
    }


def rollout_hbm(runs: dict, *, stat: str, max_delta_gib: float) -> dict:
    """Check 7."""
    peak, p95 = (
        {arm: run["train_metrics"].get(f"rollout_{name}_hbm_gib") for arm, run in runs.items()}
        for name in ("peak", "p95")
    )
    compared = peak if stat == "peak" else p95
    result = {"stat": stat, **compared, "peak_gib": peak, "p95_gib": p95, "limits": {"on_minus_off_max_gib": max_delta_gib}}  # fmt: skip
    if compared["on"] is None and compared["off"] is None:
        return {"pass": True, "status": "NO_MEM_DATA", **result}
    if compared["on"] is None or compared["off"] is None:
        return {"pass": False, "status": FAIL, **result, "error": "only one arm has memory samples"}
    delta = round(compared["on"] - compared["off"], 2)
    ok = delta <= max_delta_gib
    return {"pass": ok, "status": PASS if ok else FAIL, **result, "on_minus_off_gib": delta}


def sweep_outcome(path: str | Path | None) -> dict:
    """What the calibrated one-card sweep concluded (gates/sweep_verdict.py)."""
    if path is None:
        return {"state": "NOT_PROVIDED"}
    outcome = read_json(path)["outcome"]
    states = {"pass": GAIN, "regression": REGRESSION, "inconclusive": INCONCLUSIVE}
    if outcome not in states:
        raise ValueError(
            f"--sweep-verdict {path}: its outcome is {outcome!r}; a sweep that is not a measurement judges nothing"
        )
    return {"state": states[outcome], "path": str(path)}


def rollout_net_gain(regime: str | None, steady: dict, e2e: dict, sweep: dict) -> dict:
    """Check 8. A step capped by training shows no rollout gain, so for a train_bound pair the sweep judges alone; any
    other pair must show the gain too."""
    wait = {arm: found["rollout_wait_s"] for arm, found in steady.items()}
    confirmed = sweep["state"] == GAIN
    if regime == TRAIN_BOUND:
        basis = "the sweep alone: both arms are train_bound, so the step time shows no rollout gain"
    else:
        basis = "a gain needs the sweep's, E2E tok/GPU/s above the AKLR-off arm and the exposed rollout wait below it"
        confirmed = confirmed and (e2e.get("delta_pct") or 0) > 0 and wait["on"] < wait["off"]
    if regime is None or sweep["state"] == "NOT_PROVIDED":
        state = "NOT_JUDGED"
    elif sweep["state"] == REGRESSION:
        state = REGRESSION
    else:
        state = GAIN if confirmed else "NOT_CONFIRMED"
    return {
        "pass": state != REGRESSION,
        "state": state,
        "basis": basis,
        "sweep": sweep,
        "e2e_delta_pct": e2e.get("delta_pct"),
        "exposed_rollout_wait_s": wait,
    }


# ------------------------------------------------------------------ the verdict


def weight_epochs(on: dict, off: dict, *, steps: int, expected: int | None) -> dict:
    """Check 3, on the two logs' evidence."""
    engines: dict[int, int] = {}  # how many engines logged each epoch
    for line in on["weight_epochs"]:
        engines[line["epoch"]] = engines.get(line["epoch"], 0) + 1
    loaders = sorted({line["with_weight_loader"] for line in on["weight_epochs"]})
    counts = sorted(set(engines.values()))
    failures = {"on": on["failure_lines"], "off": off["failure_lines"]}
    moved = max(engines, default=0) >= steps - 1 and len(counts) == 1 and len(loaders) == 1 and loaders[0] > 0
    if expected is not None:
        moved = moved and counts == [ROLLOUT_ENGINES] and set(range(1, expected + 1)) <= set(engines)
    return {
        "pass": moved and not any(failures.values()),
        "expected_epochs": expected,
        "last_epoch": max(engines, default=0),
        "engines_per_epoch": counts,
        "parameters_with_weight_loader": loaders,
        "failure_lines": failures,
        "tolerated_warnings": {"on": on["tolerated_warnings"], "off": off["tolerated_warnings"]},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="where the run JSONs are")
    parser.add_argument("--out-json", type=Path, default=None, help="default: <out>/pair_verdict.json")
    parser.add_argument("--off-id", required=True, help="the off arm's run JSON is <out>/<id>.json")
    parser.add_argument("--on-id", required=True)
    parser.add_argument("--off-run-name", default="aklr_off", help="its log is <logs>/<name>.log")
    parser.add_argument("--on-run-name", default="aklr_on")
    parser.add_argument("--steps", type=int, required=True, help="the steps an arm was asked for")
    parser.add_argument("--skip-first", type=int, default=3)
    parser.add_argument("--rc-off", type=int, default=0, help="exit code of the off arm's run")
    parser.add_argument("--rc-on", type=int, default=0)
    parser.add_argument("--parse-rc-off", type=int, default=0, help="exit code of its log parser")
    parser.add_argument("--parse-rc-on", type=int, default=0)
    parser.add_argument("--max-abs-diff", type=float, default=0.0080)
    parser.add_argument("--max-kl", type=float, default=0.00030)
    parser.add_argument("--min-steady-steps", type=int, default=6)
    parser.add_argument(
        "--hbm-stat",
        choices=("p95", "peak"),
        default="p95",
        help="p95: the level held; peak: one sample of a transient",
    )
    parser.add_argument("--max-rollout-hbm-delta-gib", type=float, default=4.0)
    parser.add_argument("--sweep-verdict", type=Path, default=None, help="gates/sweep_verdict.py's JSON")
    parser.add_argument("--expect-weight-epochs", type=int, default=None)
    parser.add_argument("--expect-weight-update-equal", action="store_true")
    parser.add_argument("--expect-routing-replay-guard", action="store_true")
    parser.add_argument("--eval-scores-off", type=Path, default=None)
    parser.add_argument("--eval-scores-on", type=Path, default=None)
    parser.add_argument("--eval-problems", type=int, default=None, help="the problems of the eval set")
    parser.add_argument("--eval-delta", type=float, default=0.05)
    parser.add_argument("--tail-window", type=int, default=0, help="0: not checked")
    parser.add_argument("--tail-reward-delta", type=float, default=0.05)
    parser.add_argument("--tail-kl-loss-ratio", type=float, default=1.5)
    return parser


def verdict(args: argparse.Namespace) -> dict:
    logs = {"off": args.logs / f"{args.off_run_name}.log", "on": args.logs / f"{args.on_run_name}.log"}
    texts = {arm: path.read_text(errors="replace") for arm, path in logs.items()}
    on, off = read_evidence(logs["on"]), read_evidence(logs["off"])
    runs = {}
    for arm, run_id in (("off", args.off_id), ("on", args.on_id)):
        path = args.out / f"{run_id}.json"
        # an arm that did not parse has no run JSON: check 1 says so, and nothing of it is measured
        runs[arm] = read_json(path) if path.is_file() else {"per_step": [], "train_metrics": {}}
    done = {arm: len(run["per_step"]) for arm, run in runs.items()}
    exit_codes = {"off": args.rc_off, "on": args.rc_on}
    parser_exit_codes = {"off": args.parse_rc_off, "on": args.parse_rc_on}
    evals = {arm: daily_checks.eval_timing(text) for arm, text in texts.items()}
    traced = [level for level, found in (("route", on["plugin_trace"]), ("op", on["op_trace"])) if found]

    checks: dict[str, dict] = {}
    checks["1_both_runs_finished"] = {
        "pass": not any([*exit_codes.values(), *parser_exit_codes.values()])
        and set(done.values()) == {args.steps},
        "exit_codes": exit_codes,
        "parser_exit_codes": parser_exit_codes,
        "steps_parsed": done,
        "steps_wanted": args.steps,
    }
    checks["2_aklr_hooked_and_traced"] = {
        "pass": on["hooks"] > 0 and bool(traced) and off["hook_lines"] == 0,
        "hooks": on["hooks"],
        "trace_levels": traced,
        "routes_served": on["routes_served"],
        "ops_served": on["ops_served"],
        "aklr_off_hook_lines": off["hook_lines"],
    }
    checks["3_weight_epochs_and_no_traceback"] = weight_epochs(
        on, off, steps=args.steps, expected=args.expect_weight_epochs
    )
    checks["4_convergence_risk_screen"] = convergence_screen(
        runs, skip=args.skip_first, max_abs_diff=args.max_abs_diff, max_kl=args.max_kl
    )
    delayed = {arm: daily_checks.delayed_steps(found, done[arm]) for arm, found in evals.items()}
    checks["5_steady_state"] = state = steady_state(
        runs, delayed, skip=args.skip_first, min_steady_steps=args.min_steady_steps
    )
    common = state["common_legal_steady_steps"]
    steady = {arm: arm_steady(run, common) for arm, run in runs.items()}
    checks["6_e2e_no_regression"] = e2e = e2e_no_regression(steady)
    checks["7_rollout_peak_hbm"] = rollout_hbm(
        runs, stat=args.hbm_stat, max_delta_gib=args.max_rollout_hbm_delta_gib
    )
    checks["8_rollout_net_gain"] = rollout_net_gain(
        state["regime"], steady, e2e, sweep_outcome(args.sweep_verdict)
    )
    if args.expect_weight_update_equal:
        equal = {arm: daily_checks.weight_update_equal(text, ROLLOUT_ENGINES) for arm, text in texts.items()}
        checks["9_weight_update_equal"] = {"pass": all(e["pass"] for e in equal.values()), **equal}
    if args.expect_routing_replay_guard:
        checks["10_routing_replay_guard"] = routing_replay_guard(texts["on"])
    if args.eval_scores_off or args.eval_scores_on:
        final = daily_checks.final_eval(
            {"off": args.eval_scores_off, "on": args.eval_scores_on},
            steps=args.steps,
            delta=args.eval_delta,
            expect_problems=args.eval_problems,
        )
        for arm, point in final["arms"].items():  # how long the eval held the arm's engines
            if point is not None:
                walls = {e["rollout_id"]: e["wall_s"] for e in evals[arm]}
                point["eval_wall_s"] = walls.get(point["rollout_id"])
        checks["11_final_eval"] = final
    if args.tail_window:
        checks["12_tail_window"] = daily_checks.tail_window(
            runs,
            steps=args.steps,
            window=args.tail_window,
            reward_delta=args.tail_reward_delta,
            kl_loss_ratio=args.tail_kl_loss_ratio,
        )

    failed = sorted(name for name, check in checks.items() if not check["pass"] and name != "5_steady_state")
    outcome = FAIL if failed else PASS if state["pass"] else INSUFFICIENT
    health = {arm: engine_health(text) for arm, text in texts.items()}
    return {
        "gate": "pair_verdict",
        "state": outcome,
        "pass": outcome == PASS,
        "failed_checks": failed,
        "regime": state["regime"],
        "checks": checks,
        "health": {key: {arm: found[key] for arm, found in health.items()} for key in health["on"]},
        "runs": {"off": args.off_id, "on": args.on_id},
        "reported_not_gated": {"evals": evals, "common_legal_steady_steps": {"steps": common, **steady}},
    }


def main() -> int:
    args = build_parser().parse_args()
    result = verdict(args)
    write_json(args.out_json or args.out / "pair_verdict.json", result)
    print(
        json.dumps(
            {
                "gate": "pair_verdict",
                "state": result["state"],
                "regime": result["regime"],
                "checks": {name: check["pass"] for name, check in result["checks"].items()},
            }
        )
    )
    return EXIT_CODES[result["state"]]


if __name__ == "__main__":
    sys.exit(main())
