#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The verdict of ruler A: what the paired rounds of runners/rollout_sweep_abba.py say about two arms.

    sweep_verdict.py calibrate --raw <A/A raw.json> --out recipes/sweep_mde_calibration.yaml
    sweep_verdict.py reestimate --raw <raw.json> --out <raw.json> [--estimator min_wall]
    sweep_verdict.py judge --raw <raw.json> --calibration recipes/sweep_mde_calibration.yaml --out-json <verdict.json>

A comparison (ROLE:REFERENCE:CANDIDATE) has, per point (decode_bs32 ... decode_bs1, prefill_4k, prefill_8k), one
paired difference a round: d = ln(candidate tok/s / reference tok/s), both servers of that round. Over the n
rounds: the mean, the sample standard deviation, and the 95% confidence interval mean +/- t(n-1) * sd / sqrt(n),
reported in percent as 100 * d (positive: the candidate is faster; for a few percent the same as the relative
difference of the throughputs, and B over A is exactly minus A over B).

calibrate reads an A/A run (both arms the same: AKLR off against AKLR off, the same GPU, the same protocol) and
writes, per point, sigma: the root mean square of the paired differences, whose true mean is zero. It is the
noise of one round's pair. From it the smallest difference a run of n rounds can be held to:

    MDE(n) = max(2.5 * sigma / sqrt(n), floor)

judge gives every point exactly one of three states (they exclude each other and leave nothing out):

    GAIN_CONFIRMED   mean >  MDE and the interval's lower end > 0
    REGRESSION       mean < -MDE and the interval's upper end < 0
    INCONCLUSIVE     every other valid measurement: |mean| <= MDE (`below_mde`), or the mean beyond MDE with an
                     interval that still holds zero (`ci_spans_zero`: MDE 2%, mean +3%, interval [-1%, +7%])

A measurement that is not valid (a server that failed, a window under the protocol's minimum, fewer than
--min-rounds usable rounds, a protocol or corpus other than the calibration's) is INVALID: not a state of the
three, and never a pass. A comparison is REGRESSION when any of its points regressed, GAIN_CONFIRMED only when
every one of its points gained, INCONCLUSIVE otherwise (`gained_points` says where a gain is confirmed).

The run, over every comparison but aa: `regression` when a point regressed; `pass` when every point of every
comparison is GAIN_CONFIRMED; otherwise some point is INCONCLUSIVE, and whichever comparison it is in and
whatever the other points show, judge exits 3 the first time: the caller adds rounds to the same file
(rollout_sweep_abba.py --append) and calls judge again; a file with a second segment is judged finally, on all
its rounds, with MDE at the new n. A point still INCONCLUSIVE then leaves the run `inconclusive`, exit 2: not
proven, not green. (A kernel that speeds decode up leaves the prefill points INCONCLUSIVE: that is what the
measurement says, and it is said.)

What to do about such a result is a policy, kept apart from the statistics: --waive-inconclusive below_mde|all
with --waiver-reason writes a waiver beside the verdict (`waived`, which points it covers, why) and exits 5. The
outcome stays `inconclusive`; a waiver is never a pass.

Exit: 0 pass (or an A/A run, where nothing is gated); 1 REGRESSION (any comparison but aa); 2 INCONCLUSIVE after
the re-test; 3 re-test wanted; 4 INVALID; 5 INCONCLUSIVE after the re-test, waived; 6 an analysis only (the file
holds more than the gate's one re-test, or was judged with another re-test count, or with a calibration of
another protocol): what the rule gives on its numbers is kept under `analysis`, and nothing passes.

A file is judged only when it is whole: every round its segments asked for, every compared arm started in every
round, every point validly measured by every server. A round cut short is resumed and one with a window under the
minimum is measured again (rollout_sweep_abba.py --resume [--rerun-failed-rounds REASON]); neither is left out.

The file says its format (`verdict_version`), and a reader takes no file without it. --check NAME=EXIT_CODE
gives the exit codes of what the verdict depends on beside its numbers; one that is not 0 makes it INVALID.

Needs PyYAML for the calibration file; nothing else beyond the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

GAIN, REGRESSION, INCONCLUSIVE, INVALID = "GAIN_CONFIRMED", "REGRESSION", "INCONCLUSIVE", "INVALID"
CALIBRATION_VERSION = 1
# The verdict file's format. 2: a run passes only where every point of every comparison gained, and the file says
# which points are unresolved. A file without this version was written under the rule before (one point that
# gained made its comparison a gain) and is not a verdict a reader may take.
VERDICT_VERSION = 2
# two-sided 95% Student t, by degrees of freedom
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)  # fmt: skip
EXIT = {
    "pass": 0,
    "aa_only": 0,
    "regression": 1,
    "inconclusive": 2,
    "retest": 3,
    "invalid": 4,
    "waived": 5,
    "analysis_only": 6,
}
PRIMARY_ROLES = ("incremental", "ablation", "global")
ROLES = (*PRIMARY_ROLES, "aa")


ESTIMATORS = ("min_wall", "median")


def protocol_id(protocol: dict, corpus_sha256: str) -> str:
    """What a run and a calibration must share for the calibration's sigma to be the run's noise."""
    body = json.dumps({"protocol": protocol, "corpus": corpus_sha256}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def point_value(rows: list[dict], protocol: dict) -> float:
    """One server's throughput at a point from its measured passes (all valid), tok/s.

    min_wall (the default): each wall time is taken as the shortest of the passes, and the window is their
    difference: decode (n2 - n1) steps over min wall(n2) - min wall(n1), prefill the tokens over the shortest wall.
    What disturbs a batch from outside (a stall of 0.7 to 4.1 s, seen in 6 of the 384 batches of the A/A run
    on a shared node) only ever adds time, and adds it to one pass; the median of two passes keeps half of it.
    median: the median of the passes' own tok/s (protocols written before the estimator was named)."""
    estimator = protocol.get("estimator", "median")
    if estimator == "median":
        return statistics.median(r["tok_s"] for r in rows)
    if estimator != "min_wall":
        raise ValueError(f"estimator {estimator!r}: expected one of {list(ESTIMATORS)}")
    if rows[0]["kind"] == "decode":
        window = min(r["wall_n2_s"] for r in rows) - min(r["wall_n1_s"] for r in rows)
        return rows[0]["batch_size"] * (protocol["n2"] - protocol["n1"]) / window
    return rows[0]["prompt_tokens"] / min(r["window_s"] for r in rows)


def launch_values(launch: dict, protocol: dict) -> tuple[dict, dict]:
    """(values_tok_s, invalid_points) of one server from its passes: a point with a pass that is not valid has
    no value, and neither has one whose window, by the estimator, is under the protocol's minimum."""
    values, invalid = {}, {}
    for point in (launch.get("passes") or [{}])[0]:
        rows = [p[point] for p in launch["passes"]]
        problems = sorted({problem for r in rows for problem in r["problems"]})
        if not problems:
            value = point_value(rows, protocol)
            kind_window = (
                rows[0]["batch_size"] * (protocol["n2"] - protocol["n1"]) / value
                if rows[0]["kind"] == "decode"
                else rows[0]["prompt_tokens"] / value
            )
            if not (value > 0) or kind_window < protocol["min_window_s"]:
                problems = [f"window {kind_window:.3f} s under {protocol['min_window_s']} s"]
        if problems:
            invalid[point] = problems
        else:
            values[point] = round(value, 3)
    return values, invalid


def reestimate(raw: dict, estimator: str) -> dict:
    """A raw file's servers summarised by another estimator, from the passes it holds: the same measurements,
    another statistic of them, and so another protocol_id."""
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator {estimator!r}: expected one of {list(ESTIMATORS)}")
    out = json.loads(json.dumps(raw))
    out["reestimated_from"] = {
        "protocol_id": raw["protocol_id"],
        "estimator": raw["protocol"].get("estimator", "median"),
    }
    out["protocol"]["estimator"] = estimator
    out["protocol_id"] = protocol_id(out["protocol"], out["corpus_sha256"])
    for this_round in out["rounds"]:
        for launch in this_round["launches"]:
            if launch.get("passes") and "values_tok_s" in launch:
                launch["values_tok_s"], launch["invalid_points"] = launch_values(launch, out["protocol"])
    return out


def t975(df: int) -> float:
    if df < 1:
        raise ValueError("a confidence interval needs at least two rounds")
    return T975[df - 1] if df <= len(T975) else 1.96 + 2.4 / df


def pct(log_ratio: float) -> float:
    """A difference in percent: 100 * ln(candidate / reference). For the few percent at stake it is the relative
    difference (ln 1.03 = 2.96%), and it is exactly antisymmetric: B over A is minus A over B."""
    return 100.0 * log_ratio


def launches(raw: dict) -> dict[tuple[int, str], dict]:
    return {(r["round"], launch["arm"]): launch for r in raw["rounds"] for launch in r["launches"]}


def point_names(raw: dict) -> list[str]:
    protocol = raw["protocol"]
    return [f"decode_bs{bs}" for bs in protocol["decode_bs"]] + [p["name"] for p in protocol["prefill"]]


def paired(
    raw: dict, reference: str, candidate: str, point: str
) -> tuple[list[float], list[dict], list[int]]:
    """ln(candidate / reference) of every round whose two servers both measured the point, the rounds left out
    with why, and the rounds used."""
    by_launch, diffs, dropped, used = launches(raw), [], [], []
    for this_round in raw["rounds"]:
        index, values = this_round["round"], {}
        for arm in (reference, candidate):
            launch = by_launch.get((index, arm))
            if launch is None:
                dropped.append({"round": index, "arm": arm, "why": "the round did not start this arm"})
            elif not launch.get("ok"):
                dropped.append({"round": index, "arm": arm, "why": launch.get("error", "the server failed")})
            elif point not in launch.get("values_tok_s", {}):
                why = "; ".join(launch.get("invalid_points", {}).get(point, ["not measured"]))
                dropped.append({"round": index, "arm": arm, "why": why})
            else:
                values[arm] = launch["values_tok_s"][point]
        if len(values) == 2:
            diffs.append(math.log(values[candidate] / values[reference]))
            used.append(index)
    return diffs, dropped, used


def retest_first_round(raw: dict) -> int | None:
    """The first round of the first re-test: a segment is one call of the runner that added rounds, the first
    is the run and each further one a re-test."""
    segments = [s for s in raw.get("segments", []) if s.get("rounds", 1) > 0]
    return segments[1].get("first_round") if len(segments) > 1 else None


def interval(diffs: list[float]) -> dict:
    n = len(diffs)
    mean = statistics.fmean(diffs)
    sd = statistics.stdev(diffs)
    half = t975(n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "lo": mean - half, "hi": mean + half}


def mde_pct(sigma_pct: float, rounds: int, floor_pct: float) -> float:
    return max(2.5 * sigma_pct / math.sqrt(rounds), floor_pct)


def judge_point(diffs: list[float], dropped: list[dict], calibration: dict | None, min_rounds: int,
                used: list[int] | None = None, retest_from: int | None = None) -> dict:  # fmt: skip
    result: dict = {"rounds_used": len(diffs), "rounds_dropped": dropped}
    if calibration is None:
        return {**result, "state": INVALID, "why": "the calibration has no sigma for this point"}
    if len(diffs) < min_rounds:
        return {**result, "state": INVALID, "why": f"{len(diffs)} usable rounds, {min_rounds} needed"}
    if retest_from is not None and used is not None and not any(r >= retest_from for r in used):
        # rounds were added and none of them measured this point: the first verdict stands unanswered
        return {
            **result,
            "state": INVALID,
            "why": "the re-test measured nothing: no usable round among those added",
        }
    stats = interval(diffs)
    delta, lo, hi = pct(stats["mean"]), pct(stats["lo"]), pct(stats["hi"])
    mde = mde_pct(calibration["sigma_pair_pct"], stats["n"], calibration["floor_pct"])
    if delta > mde and lo > 0:
        state, why = GAIN, "the mean is above MDE and the interval's lower end above zero"
    elif delta < -mde and hi < 0:
        state, why = REGRESSION, "the mean is below -MDE and the interval's upper end below zero"
    elif abs(delta) <= mde:
        state, why = INCONCLUSIVE, "below_mde"
    else:
        state, why = INCONCLUSIVE, "ci_spans_zero"
    sd_pct = 100.0 * stats["sd"]
    return {
        **result,
        "state": state,
        "why": why,
        "delta_pct": round(delta, 4),
        "ci_lo_pct": round(lo, 4),
        "ci_hi_pct": round(hi, 4),
        "mde_pct": round(mde, 4),
        "sd_pair_pct": round(sd_pct, 4),
        "sigma_calibrated_pct": calibration["sigma_pair_pct"],
        # a run several times noisier than the calibration's was not measured under the calibration's conditions
        "noise_ratio": round(sd_pct / calibration["sigma_pair_pct"], 2)
        if calibration["sigma_pair_pct"]
        else None,
        "paired_diffs_pct": [round(pct(d), 4) for d in diffs],
    }


def judge_comparison(raw: dict, comparison: dict, calibration: dict, min_rounds: int) -> dict:
    points = {}
    for point in point_names(raw):
        diffs, dropped, used = paired(raw, comparison["reference"], comparison["candidate"], point)
        sigma = calibration["points"].get(point)
        entry = None if sigma is None else {**sigma, "floor_pct": calibration["floor_pct"]}
        points[point] = judge_point(diffs, dropped, entry, min_rounds, used, retest_first_round(raw))
    states = [p["state"] for p in points.values()]
    # a comparison is as good as its weakest point: a gain is confirmed only where every point's is
    if REGRESSION in states:
        overall = REGRESSION
    elif INVALID in states:
        overall = INVALID
    elif all(state == GAIN for state in states):
        overall = GAIN
    else:
        overall = INCONCLUSIVE
    return {
        **comparison,
        "overall": overall,
        "points": points,
        "regressed_points": sorted(n for n, p in points.items() if p["state"] == REGRESSION),
        "gained_points": sorted(n for n, p in points.items() if p["state"] == GAIN),
        "inconclusive_points": sorted(n for n, p in points.items() if p["state"] == INCONCLUSIVE),
        "ci_spans_zero_points": sorted(n for n, p in points.items() if p.get("why") == "ci_spans_zero"),
        "invalid_points": sorted(n for n, p in points.items() if p["state"] == INVALID),
    }


WAIVER_POLICIES = ("below_mde", "all")


def incomplete(raw: dict, comparisons: list[dict]) -> list[str]:
    """Why the file is not a whole measurement (empty: it is). Every round its segments asked for is there, every
    round started every arm that is compared, and every such server measured every point validly. A round that
    was cut short is resumed, and one with a window under the minimum is measured again and said so
    (rounds_rerun): neither is left out and the rest judged, since what is left out is not chosen at random."""
    problems = []
    present = sorted(r["round"] for r in raw.get("rounds", []))
    asked: set[int] = set()
    for segment in raw.get("segments", []):
        if not isinstance(segment.get("first_round"), int) or not isinstance(segment.get("rounds"), int):
            problems.append("a segment does not say which rounds it asked for (first_round, rounds)")
            continue
        asked |= set(range(segment["first_round"], segment["first_round"] + segment["rounds"]))
    if not raw.get("segments"):
        problems.append("the file has no segment: it does not say which rounds were asked for")
    missing, extra = sorted(asked - set(present)), sorted(set(present) - asked)
    if missing:
        problems.append(
            f"rounds {missing} were asked for and are not in the file: the call was cut short; resume it"
        )
    if extra or len(present) != len(set(present)):
        problems.append(f"rounds {extra or present} are in the file and no segment asked for them, or twice")
    arms = sorted(
        {arm for c in comparisons for arm in (c["reference"], c["candidate"])} & set(raw.get("arms", {}))
    )
    points = point_names(raw) if "protocol" in raw else []
    for this_round in raw.get("rounds", []):
        by_arm = {launch["arm"]: launch for launch in this_round["launches"]}
        for arm in arms:
            launch = by_arm.get(arm)
            if launch is None:
                problems.append(
                    f"round {this_round['round']} did not start arm {arm}: the call was cut short; resume it"
                )
            elif launch.get("ok"):
                bad = sorted(
                    set(launch.get("invalid_points", {}))
                    | {p for p in points if p not in launch.get("values_tok_s", {})}
                )
                if bad:
                    why = "; ".join(launch.get("invalid_points", {}).get(bad[0], ["not measured"]))
                    problems.append(f"round {this_round['round']} arm {arm}: {bad} not validly measured ({why}): "
                                    "measure the round again (--resume --rerun-failed-rounds)")  # fmt: skip
    return problems[:12]


def judge(raw: dict, calibration: dict, *, comparisons: list[dict] | None = None, min_rounds: int = 3,
          max_retests: int = 1, allow_protocol_mismatch: bool = False, confirm_regression: bool = False,
          waiver: dict | None = None, checks: dict[str, int] | None = None, dashboard: bool = False) -> dict:  # fmt: skip
    """The verdict of a raw file as a dict; `outcome` is one of EXIT's names.

    `dashboard` is the daily run's reading (rl_e2e/run_track_b.py): its rounds are measured once, at once on the
    cards of one pod, and no re-test follows. The three states of every point are as ever; a point that is
    INCONCLUSIVE leaves the outcome `inconclusive` straight away instead of asking for rounds nobody will add,
    and a REGRESSION is one without `confirm_regression`. Nothing else changes: an `inconclusive` outcome is
    not a pass, and what a daily run does with it (shows it, and alarms only on a REGRESSION) is its own policy.

    The statistics and the policy are kept apart. `outcome` is the statistics alone: pass only when every point
    of every comparison but aa is GAIN_CONFIRMED. A point that is INCONCLUSIVE asks for the one re-test, whichever
    comparison it is in and whatever the other points show; still INCONCLUSIVE after it, the outcome is
    `inconclusive` and stays so. `waiver` ({"policy": "below_mde" | "all", "reason": text}) is a decision someone
    took about such a result, written beside it (`waived`, exit 5): it never turns the outcome into a pass, and it
    applies only to a run whose one re-test was done (the gate's re-test count, `max_retests` 1).

    `checks` are the exit codes of what the measurement's meaning depends on beside the numbers (the runner's
    rounds, the traced starts, the ablated arm shown not to serve a target), by name: one that is not 0 makes the
    verdict INVALID, whatever the numbers say. The file a caller publishes for others to read is judged with
    them; a file judged before they were known is provisional."""
    comparisons = comparisons or raw.get("comparisons") or []
    problems = []
    if not comparisons:
        problems.append("no comparison: neither --compare nor the raw file names one")
    if raw.get("protocol_id") != calibration.get("protocol_id"):
        text = (f"the run's protocol {raw.get('protocol_id')} is not the calibration's "
                f"{calibration.get('protocol_id')}: its sigma was measured under another protocol or corpus")  # fmt: skip
        if not allow_protocol_mismatch:
            problems.append(text)
    arms = set(raw.get("arms", {}))
    for c in comparisons:
        if c["role"] not in ROLES:
            problems.append(f"comparison role {c['role']!r} is not one of {list(ROLES)}")
        if {c["reference"], c["candidate"]} - arms:
            problems.append(
                f"comparison {c['role']}: {c['reference']} or {c['candidate']} is not an arm of the run"
            )
    if waiver is not None and (
        waiver.get("policy") not in WAIVER_POLICIES or not str(waiver.get("reason", "")).strip()
    ):
        problems.append(f"a waiver names a policy of {list(WAIVER_POLICIES)} and says why")
    # a segment is one call of the runner that added rounds: the first is the run, each further one a re-test
    retests_done = max(sum(1 for segment in raw.get("segments", []) if segment.get("rounds", 1) > 0) - 1, 0)
    if not raw.get("rounds"):
        problems.append("the raw file holds no round")
    # a server that failed is a result of its own (a crash of the change, or a broken measurement): the rounds
    # around it are not judged as if it had not happened. A round run again says so in the file (rounds_rerun).
    failed = [f"round {r['round']} {launch['arm']}: {launch.get('error', 'the server failed')}"[:300]
              for r in raw.get("rounds", []) for launch in r["launches"] if not launch.get("ok")]  # fmt: skip
    if failed:
        problems.append(f"{len(failed)} server(s) of the run failed: {failed[:4]}")
    problems += incomplete(raw, comparisons)
    broken = sorted(name for name, code in (checks or {}).items() if code != 0)
    if broken:
        problems.append(
            f"what the verdict depends on did not hold: {[f'{name} (exit {checks[name]})' for name in broken]}"
        )
    if max_retests < 0:
        problems.append("--max-retests is not negative")
    mismatch = raw.get("protocol_id") != calibration.get("protocol_id")
    not_gate_grade = [text for text, wrong in (
        (f"--max-retests {max_retests}: the gate re-tests once", max_retests != 1),
        (f"the file holds {retests_done} re-tests: the gate allows one", retests_done > 1),
        ("the calibration is of another protocol or corpus than the run (--allow-protocol-mismatch)", mismatch),
    ) if wrong]  # fmt: skip
    gate_grade = not not_gate_grade
    verdict: dict = {
        "gate": "sweep_verdict",
        "verdict_version": VERDICT_VERSION,
        "rounds": len(raw.get("rounds", [])),
        "retests_done": retests_done,
        "max_retests": max_retests,
        # The gate re-tests once, and judges with the sigma of its own protocol. A file with more than one
        # re-test in it (a result that stayed open, measured on until it closed), a re-test count other than 1,
        # or a calibration of another protocol gives an analysis, never a pass and never a waiver.
        "gate_grade": gate_grade,
        "not_gate_grade_because": not_gate_grade,
        "checks": dict(checks or {}),
        "confirm_regression": confirm_regression,
        "mode": "dashboard" if dashboard else "gate",
        "protocol_id": raw.get("protocol_id"),
        "calibration_protocol_id": calibration.get("protocol_id"),
        "protocol_mismatch_allowed": bool(allow_protocol_mismatch and mismatch),
        "fingerprint": raw.get("fingerprint"),
        "rounds_rerun": raw.get("rounds_rerun", []),
        "rule": "per point: GAIN_CONFIRMED: mean > MDE and ci_lo > 0; REGRESSION: mean < -MDE and ci_hi < 0; "
                "INCONCLUSIVE: every other valid measurement; MDE = max(2.5 * sigma / sqrt(rounds), floor). The run: "
                "regression when any point regressed; pass when every point of every comparison gained; any "
                "INCONCLUSIVE point asks for one re-test and is `inconclusive` (not green) when it stays",
        "comparisons": [],
        "unresolved_points": [],
        "waived": False,
        "waiver": None,
    }  # fmt: skip
    if problems:
        return {**verdict, "state": INVALID, "outcome": "invalid", "final": "invalid", "pass": False, "blocking": True,
                "needs_retest": False, "gain_confirmed": False, "problems": problems,
                "label": "the measurement is not valid: nothing is concluded from it"}  # fmt: skip
    judged = [judge_comparison(raw, c, calibration, min_rounds) for c in comparisons]
    verdict["comparisons"] = judged
    gating = [c for c in judged if c["role"] != "aa"]
    unresolved = [
        {"role": c["role"], "reference": c["reference"], "candidate": c["candidate"], "point": n, "why": p["why"],
         "delta_pct": p["delta_pct"], "ci_lo_pct": p["ci_lo_pct"], "ci_hi_pct": p["ci_hi_pct"], "mde_pct": p["mde_pct"]}
        for c in gating for n, p in c["points"].items() if p["state"] == INCONCLUSIVE
    ]  # fmt: skip
    if any(c["overall"] == REGRESSION for c in gating):
        # --confirm-regression: a regression blocks only once a re-test, judged on all rounds, still shows it
        state = REGRESSION
        outcome = (
            "retest" if confirm_regression and not dashboard and retests_done < max_retests else "regression"
        )
    elif any(c["overall"] == INVALID for c in judged):
        state, outcome = INVALID, "invalid"
    elif not gating:  # A/A only: nothing is gated; a point that is not INCONCLUSIVE is a false positive
        state, outcome = INCONCLUSIVE, "aa_only"
    elif unresolved:
        state = INCONCLUSIVE
        outcome = "retest" if retests_done < max_retests and not dashboard else "inconclusive"
    else:
        state, outcome = GAIN, "pass"
    analysis = None
    if not gate_grade and outcome not in ("invalid", "aa_only"):
        # what the rule gives on these numbers is kept as an analysis; it is no outcome of the gate
        analysis = {"state": state, "outcome": outcome}
        outcome = "analysis_only"
    final = outcome
    if waiver is not None and outcome == "analysis_only":
        verdict["waiver"] = {
            "policy": waiver["policy"],
            "reason": waiver["reason"],
            "covers": [],
            "not_applied": f"not a verdict of the gate: {not_gate_grade}",
        }
    elif waiver is not None and outcome == "inconclusive" and retests_done < 1:
        # a waiver is a decision about a result that stayed open after the gate's one re-test, not instead of it
        verdict["waiver"] = {
            "policy": waiver["policy"],
            "reason": waiver["reason"],
            "covers": [],
            "not_applied": f"the gate's one re-test was not run (retests_done {retests_done})",
        }
    elif waiver is not None and outcome == "inconclusive":
        covered = [u for u in unresolved if waiver["policy"] == "all" or u["why"] == "below_mde"]
        left = [u for u in unresolved if u not in covered]
        verdict["waiver"] = {
            "policy": waiver["policy"],
            "reason": waiver["reason"],
            "covers": [f"{u['role']}:{u['point']}" for u in covered],
            "does_not_cover": [f"{u['role']}:{u['point']}" for u in left],
        }
        if not left:
            verdict["waived"], final = True, "waived"
    gained = sorted({f"{c['role']}:{n}" for c in gating for n in c["gained_points"]})
    verdict.update(
        state=state,
        outcome=outcome,
        final=final,
        unresolved_points=unresolved,
        gained_points=gained,
        needs_retest=outcome == "retest",
        blocking=outcome in ("regression", "invalid"),
        gain_confirmed=outcome == "pass",
        analysis=analysis,
        **{"pass": outcome == "pass"},
        aa_false_positives=[
            {"reference": c["reference"], "candidate": c["candidate"], "point": n, "state": p["state"]}
            for c in judged if c["role"] == "aa"
            for n, p in c["points"].items() if p["state"] in (GAIN, REGRESSION)
        ],
        label={
            "pass": "a gain is confirmed at every point of every comparison and nothing regressed",
            "regression": "a point regressed beyond MDE with an interval that excludes zero: blocked",
            "inconclusive": f"{len(unresolved)} point(s) "
                            + ("INCONCLUSIVE in the daily run's rounds" if dashboard else "still INCONCLUSIVE after the re-test")
                            + f" (gains confirmed at {len(gained)}): not proven, not green; no significant regression "
                            "was detected",
            "waived": f"{len(unresolved)} point(s) still INCONCLUSIVE after the re-test, accepted by a waiver "
                      "(not a statistical pass): see `waiver`",
            "retest": "re-test wanted: add rounds to the same file (--append) and judge again, once",
            "invalid": "the measurement is not valid: nothing is concluded from it",
            "aa_only": "an A/A run: nothing is gated",
            "analysis_only": f"an analysis, not a verdict of the gate ({'; '.join(not_gate_grade)}): it passes "
                             "nothing and takes no waiver",
        }[final],
    )  # fmt: skip
    return verdict


def calibrate(
    raw: dict, *, floor_pct: float, min_pairs: int = 8, rounds_table: tuple[int, ...] = (3, 4, 5, 6, 8)
) -> dict:
    """Per-point sigma of an A/A run: every aa comparison of the raw file, pooled."""
    pairs = [c for c in raw.get("comparisons", []) if c["role"] == "aa"]
    if not pairs:
        raise ValueError("the raw file names no aa comparison (--compare aa:<arm>:<arm>)")
    for c in pairs:
        a, b = raw["arms"][c["reference"]], raw["arms"][c["candidate"]]
        if {k: v for k, v in a.items() if k != "name"} != {k: v for k, v in b.items() if k != "name"}:
            raise ValueError(
                f"aa:{c['reference']}:{c['candidate']}: the two arms are not the same configuration"
            )
    by_launch, points = launches(raw), {}
    for point in point_names(raw):
        diffs, dropped, second_minus_first = [], [], []
        for c in pairs:
            d, gone, _used = paired(raw, c["reference"], c["candidate"], point)
            diffs += d
            dropped += gone
            for this_round in raw["rounds"]:
                order = [a for a in this_round["order"] if a in (c["reference"], c["candidate"])]
                values = [
                    by_launch[(this_round["round"], a)].get("values_tok_s", {}).get(point) for a in order
                ]
                if len(values) == 2 and all(values):
                    second_minus_first.append(math.log(values[1] / values[0]))
        if len(diffs) < min_pairs:
            # a sigma of three pairs is within 0.27-1.77 times the true one (95%); of eight, 0.53-1.48
            points[point] = {
                "error": f"{len(diffs)} usable pairs, {min_pairs} needed; rounds dropped: {dropped}"
            }
            continue
        stats = interval(diffs)
        values = [launch["values_tok_s"][point] for launch in by_launch.values()
                  if launch.get("ok") and point in launch.get("values_tok_s", {})]  # fmt: skip
        windows = [p[point]["window_s"] for launch in by_launch.values() if launch.get("ok")
                   for p in launch.get("passes", []) if point in p]  # fmt: skip
        sigma = 100.0 * math.sqrt(statistics.fmean(d * d for d in diffs))
        points[point] = {
            # the root mean square of the paired differences about zero, their true mean in an A/A run
            "sigma_pair_pct": round(sigma, 4),
            "sd_pair_pct": round(100.0 * stats["sd"], 4),
            "n_pairs": stats["n"],
            "bias_pct": round(pct(stats["mean"]), 4),
            "bias_ci95_pct": [round(pct(stats["lo"]), 4), round(pct(stats["hi"]), 4)],
            "bias_ci_holds_zero": stats["lo"] <= 0.0 <= stats["hi"],
            "max_abs_pair_pct": round(max(abs(pct(d)) for d in diffs), 4),
            # the server started second against the one started first, whatever its arm: an order effect
            "second_minus_first_pct": round(pct(statistics.fmean(second_minus_first)), 4),
            # every server of the run as one sample: sigma_pair is sqrt(2) times this when nothing drifts
            "launch_cv_pct": round(100.0 * statistics.stdev(values) / statistics.fmean(values), 4),
            "median_tok_s": round(statistics.median(values), 1),
            "median_window_s": round(statistics.median(windows), 3) if windows else None,
            "mde_pct_by_rounds": {n: round(mde_pct(sigma, n, floor_pct), 4) for n in rounds_table},
            "paired_diffs_pct": [round(pct(d), 4) for d in diffs],
        }
    measured = [p for p in points.values() if "error" not in p]
    return {
        "calibration_version": CALIBRATION_VERSION,
        "protocol_id": raw["protocol_id"],
        "protocol": raw["protocol"],
        "corpus_sha256": raw["corpus_sha256"],
        "model": raw.get("model"),
        "floor_pct": floor_pct,
        "mde_rule": "MDE(rounds) = max(2.5 * sigma_pair_pct / sqrt(rounds), floor_pct)",
        "source": {
            **({"reestimated_from": raw["reestimated_from"]} if "reestimated_from" in raw else {}),
            "rounds": len(raw["rounds"]),
            "servers": sum(len(r["launches"]) for r in raw["rounds"]),
            "segments": [{k: v for k, v in seg.items() if k != "host"} for seg in raw.get("segments", [])],
            "arms": {name: {k: v for k, v in arm.items() if k != "name"} for name, arm in raw["arms"].items()},
            "note": raw.get("note", ""),
            "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        # the design's target for the ruler was "< 1%-2%": stated as measured, per point
        "design_target": {
            "sigma_under_1pct": sorted(n for n, p in points.items() if "error" not in p and p["sigma_pair_pct"] < 1.0),
            "sigma_1_to_2pct": sorted(n for n, p in points.items() if "error" not in p and 1.0 <= p["sigma_pair_pct"] < 2.0),
            "sigma_2pct_or_more": sorted(n for n, p in points.items() if "error" not in p and p["sigma_pair_pct"] >= 2.0),
            "max_sigma_pair_pct": max((p["sigma_pair_pct"] for p in measured), default=None),
            "max_mde_pct_at_4_rounds": max((p["mde_pct_by_rounds"][4] for p in measured), default=None),
        },
        "points": points,
    }  # fmt: skip


def load_calibration(path: str) -> dict:
    import yaml

    calibration = yaml.safe_load(Path(path).read_text())
    if not isinstance(calibration, dict) or calibration.get("calibration_version") != CALIBRATION_VERSION:
        raise ValueError(f"{path}: not a calibration of version {CALIBRATION_VERSION}")
    calibration["points"] = {n: p for n, p in calibration.get("points", {}).items() if "sigma_pair_pct" in p}
    return calibration


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    cal = commands.add_parser("calibrate", help="sigma and MDE per point from an A/A run")
    cal.add_argument("--raw", required=True)
    cal.add_argument("--out", required=True, help="recipes/sweep_mde_calibration.yaml")
    cal.add_argument("--floor-pct", type=float, default=0.5, help="the absolute floor of MDE, percent")
    cal.add_argument("--min-pairs", type=int, default=8, help="A/A pairs a point's sigma needs")
    cal.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="a field of `source` (image, gpu)"
    )
    again = commands.add_parser("reestimate", help="a raw file's servers summarised by another estimator")
    again.add_argument("--raw", required=True)
    again.add_argument("--out", required=True)
    again.add_argument("--estimator", default="min_wall", choices=ESTIMATORS)
    run = commands.add_parser("judge", help="the three-state verdict of a run")
    run.add_argument("--raw", required=True)
    run.add_argument("--calibration", required=True)
    run.add_argument(
        "--compare", action="append", default=[], help="ROLE:REFERENCE:CANDIDATE (default: the raw file's)"
    )
    run.add_argument("--waive-inconclusive", choices=WAIVER_POLICIES, default=None,
                     help="a decision about points still INCONCLUSIVE after the re-test, written beside the verdict: "
                     "below_mde accepts those whose mean is within MDE (a change of routes alone), all accepts any; "
                     "the outcome stays inconclusive and the exit code is 5, not 0")  # fmt: skip
    run.add_argument(
        "--waiver-reason", default="", help="why, and by whom; required with --waive-inconclusive"
    )
    run.add_argument("--min-rounds", type=int, default=3)
    run.add_argument("--max-retests", type=int, default=1,
                     help="the gate re-tests once (1); another count gives an analysis (`gate_grade: false`, outcome "
                     "analysis_only, exit 6): it passes nothing and takes no waiver")  # fmt: skip
    run.add_argument("--check", action="append", default=[], metavar="NAME=EXIT_CODE",
                     help="the exit code of something the verdict depends on beside the numbers (the runner, the "
                     "traced starts, the ablated arm's check); one that is not 0 makes the verdict INVALID")  # fmt: skip
    run.add_argument("--confirm-regression", action="store_true",
                     help="a REGRESSION asks for the one re-test first (exit 3) and blocks when it is still there")  # fmt: skip
    run.add_argument("--dashboard", action="store_true",
                     help="the daily run's reading: no re-test is asked for, a point that is INCONCLUSIVE leaves the "
                     "outcome inconclusive (exit 2) at once; the daily board shows it and alarms on a REGRESSION only")  # fmt: skip
    run.add_argument("--allow-protocol-mismatch", action="store_true",
                     help="judge a run of another protocol with this calibration's sigma: an analysis for a smoke test "
                     "(outcome analysis_only, exit 6), not a verdict of the gate")  # fmt: skip
    run.add_argument("--out-json", required=True)
    args = parser.parse_args()

    if args.command == "reestimate":
        out = reestimate(json.loads(Path(args.raw).read_text()), args.estimator)
        Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print(
            json.dumps(
                {"reestimated": args.out, "estimator": args.estimator, "protocol_id": out["protocol_id"]}
            )
        )
        return 0

    if args.command == "calibrate":
        import yaml

        raw = json.loads(Path(args.raw).read_text())
        calibration = calibrate(raw, floor_pct=args.floor_pct, min_pairs=args.min_pairs)
        calibration["source"].update(dict(item.split("=", 1) for item in args.set))
        calibration["source"]["raw"] = Path(args.raw).name
        header = ("# Written by `gates/sweep_verdict.py calibrate` from an A/A run of runners/rollout_sweep_abba.py.\n"
                  "# The numbers are measurements: re-calibrate rather than edit them.\n")  # fmt: skip
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(header + yaml.safe_dump(calibration, sort_keys=False, width=110))
        table = {
            n: (p.get("sigma_pair_pct"), p.get("mde_pct_by_rounds", {}).get(4))
            for n, p in calibration["points"].items()
        }
        print(json.dumps({"calibration": args.out, "sigma_pair_pct, mde_pct@4": table}))
        return 0 if all("error" not in p for p in calibration["points"].values()) else 4

    comparisons = []
    for text in args.compare:
        role, reference, candidate = (text.split(":") + ["", ""])[:3]
        comparisons.append({"role": role, "reference": reference, "candidate": candidate})
    try:
        verdict = judge(
            json.loads(Path(args.raw).read_text()),
            load_calibration(args.calibration),
            comparisons=comparisons,
            waiver=None
            if args.waive_inconclusive is None
            else {"policy": args.waive_inconclusive, "reason": args.waiver_reason},
            min_rounds=args.min_rounds,
            max_retests=args.max_retests,
            allow_protocol_mismatch=args.allow_protocol_mismatch,
            confirm_regression=args.confirm_regression,
            dashboard=args.dashboard,
            checks={name: int(code) for name, code in (item.split("=", 1) for item in args.check)},
        )
    except (
        Exception
    ) as error:  # a raw file or a calibration that does not read is INVALID (4), not a REGRESSION (1)
        verdict = {
            "gate": "sweep_verdict", "verdict_version": VERDICT_VERSION, "state": INVALID, "outcome": "invalid",
            "final": "invalid", "pass": False,
            "blocking": True, "needs_retest": False, "gain_confirmed": False, "waived": False, "comparisons": [],
            "unresolved_points": [], "label": "the measurement is not valid: nothing is concluded from it",
            "problems": [f"{type(error).__name__}: {error}"[:1000]],
        }  # fmt: skip
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "gate": "sweep_verdict", "state": verdict["state"], "outcome": verdict["outcome"], "final": verdict["final"],
        "label": verdict["label"],
        "comparisons": {f"{c['role']}:{c['reference']}:{c['candidate']}": c["overall"] for c in verdict["comparisons"]},
        **({"problems": verdict["problems"]} if "problems" in verdict else {}),
    }))  # fmt: skip
    return EXIT[verdict["final"]]


if __name__ == "__main__":
    sys.exit(main())
