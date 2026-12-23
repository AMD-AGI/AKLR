#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The verdict of the rollout sweep: what the paired rounds of runners/rollout_sweep.py say about two arms.

    sweep_verdict.py calibrate --raw <A/A raw.json> --out recipes/sweep_mde_calibration.yaml [--set KEY=VALUE]

Each round gives a point one paired difference d = 100 * ln(candidate tok/s / reference tok/s), in percent; it is
antisymmetric, and for a few percent it is the relative difference. Over n rounds: the mean and its 95% interval.

calibrate reads an A/A run (both arms AKLR off) and writes each point's sigma: the root mean square of the paired
differences, whose true mean is zero. The smallest difference n rounds can be held to is

    MDE(n) = max(2.5 * sigma / sqrt(n), floor)

judge() gives every point one of three states:

    GAIN_CONFIRMED   mean >  MDE and the interval's lower end > 0
    REGRESSION       mean < -MDE and the interval's upper end < 0
    INCONCLUSIVE     everything else: |mean| <= MDE (`below_mde`), or an interval that holds zero (`ci_spans_zero`)

A comparison, and the run (`outcome`), is as good as its weakest point: a regression when any point regressed, a pass
when every point gained, inconclusive otherwise. The run is `invalid`, and nothing is concluded, when a round asked
for is missing, a server failed, a point was not validly measured, or the calibration is of another protocol: what
is missing is not missing at random, so the rest is not judged without it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import read_json, sha256_json, utc_now

GAIN, REGRESSION, INCONCLUSIVE = "GAIN_CONFIRMED", "REGRESSION", "INCONCLUSIVE"
# two-sided 95% Student t, by degrees of freedom
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131)  # fmt: skip
FLOOR_PCT = 0.5
MIN_CALIBRATION_PAIRS = (
    8  # the sigma of three pairs is within 0.27-1.77 times the true one (95%); of eight, 0.53-1.48
)


def protocol_id(protocol: dict, corpus_sha256: str) -> str:
    """What a run and a calibration must share for the calibration's sigma to be the run's noise."""
    return sha256_json({"protocol": protocol, "corpus": corpus_sha256})[:16]


def point_names(protocol: dict) -> list[str]:
    return [f"decode_bs{bs}" for bs in protocol["decode_bs"]] + [p["name"] for p in protocol["prefill"]]


def paired(raw: dict, comparison: dict, point: str) -> list[float]:
    """The point's difference in every round, percent."""
    diffs = []
    for this_round in raw["rounds"]:
        values = {launch["arm"]: launch["values_tok_s"][point] for launch in this_round["launches"]}
        diffs.append(100.0 * math.log(values[comparison["candidate"]] / values[comparison["reference"]]))
    return diffs


def mde_pct(sigma_pct: float, rounds: int, floor_pct: float) -> float:
    return max(2.5 * sigma_pct / math.sqrt(rounds), floor_pct)


def judge_point(diffs: list[float], sigma_pct: float, floor_pct: float) -> dict:
    n, delta, sd = len(diffs), statistics.fmean(diffs), statistics.stdev(diffs)
    half = T975[n - 2] * sd / math.sqrt(n)
    lo, hi, mde = delta - half, delta + half, mde_pct(sigma_pct, n, floor_pct)
    if delta > mde and lo > 0:
        state, why = GAIN, "the mean is above MDE and the interval's lower end above zero"
    elif delta < -mde and hi < 0:
        state, why = REGRESSION, "the mean is below -MDE and the interval's upper end below zero"
    else:
        state, why = INCONCLUSIVE, "below_mde" if abs(delta) <= mde else "ci_spans_zero"
    return {
        "state": state,
        "why": why,
        "rounds_used": n,
        "delta_pct": round(delta, 4),
        "ci_lo_pct": round(lo, 4),
        "ci_hi_pct": round(hi, 4),
        "mde_pct": round(mde, 4),
        "sd_pair_pct": round(sd, 4),
        "sigma_calibrated_pct": sigma_pct,
        # well above 1: the run was not measured under the calibration's conditions
        "noise_ratio": round(sd / sigma_pct, 2),
        "paired_diffs_pct": [round(d, 4) for d in diffs],
    }


def weakest(states: set[str]) -> str:
    if REGRESSION in states:
        return REGRESSION
    return GAIN if states == {GAIN} else INCONCLUSIVE


def incomplete(raw: dict) -> list[str]:
    """Why the file is not a whole measurement (empty: it is)."""
    problems = []
    (segment,) = raw["segments"]
    asked = range(segment["first_round"], segment["first_round"] + segment["rounds"])
    missing = sorted(set(asked) - {r["round"] for r in raw["rounds"]})
    if missing:
        problems.append(f"rounds {missing} were asked for and are not in the file")
    for this_round in raw["rounds"]:
        launches = {launch["arm"]: launch for launch in this_round["launches"]}
        for arm in raw["arms"]:
            where, launch = f"round {this_round['round']} arm {arm}", launches.get(arm)
            if launch is None:
                problems.append(f"{where} was not started")
            elif not launch["ok"]:
                problems.append(f"{where}: the server failed: {launch['error']}"[:300])
            elif launch["invalid_points"]:
                problems.append(f"{where}: not validly measured: {launch['invalid_points']}")
    return problems


def judge(raw: dict, calibration: dict, *, min_rounds: int, checks: dict[str, int]) -> dict:
    """The verdict of a raw file; `outcome` is pass, inconclusive, regression or invalid. `checks` are the exit codes
    of what the numbers depend on (the runner's calls), by name: one that is not 0 makes the verdict invalid."""
    problems = incomplete(raw)
    if raw["protocol_id"] != calibration["protocol_id"]:
        problems.append(
            f"the run's protocol {raw['protocol_id']} is not the calibration's {calibration['protocol_id']}: its sigma "
            "is not this run's noise; calibrate again"
        )
    if len(raw["rounds"]) < min_rounds:
        problems.append(f"{len(raw['rounds'])} rounds, {min_rounds} needed")
    problems += [f"{name} ended with exit code {code}" for name, code in sorted(checks.items()) if code]
    verdict = {
        "gate": "sweep_verdict",
        "outcome": "invalid",
        "problems": problems,
        "comparisons": [],
        "rounds": len(raw["rounds"]),
        "checks": checks,
        "protocol_id": raw["protocol_id"],
    }
    if problems:
        return verdict
    for comparison in raw["comparisons"]:
        points = {
            point: judge_point(
                paired(raw, comparison, point),
                calibration["points"][point]["sigma_pair_pct"],
                calibration["floor_pct"],
            )
            for point in point_names(raw["protocol"])
        }
        overall = weakest({p["state"] for p in points.values()})
        verdict["comparisons"].append({**comparison, "overall": overall, "points": points})
    verdict["outcome"] = {GAIN: "pass", REGRESSION: "regression", INCONCLUSIVE: "inconclusive"}[
        weakest({c["overall"] for c in verdict["comparisons"]})
    ]
    return verdict


def calibrate(raw: dict, source: dict[str, str]) -> dict:
    """The calibration of an A/A run. `source` says where it was measured (image, gpu, ...)."""
    (comparison,) = raw["comparisons"]
    arms = [
        {k: v for k, v in raw["arms"][comparison[side]].items() if k != "name"}
        for side in ("reference", "candidate")
    ]
    if comparison["role"] != "aa" or arms[0] != arms[1]:
        raise ValueError(
            f"{comparison}: not an A/A run (--compare aa:<arm>:<arm>, two arms of one configuration)"
        )
    if problems := incomplete(raw):
        raise ValueError(f"the A/A run is not a whole measurement, measure it again: {problems}")
    if len(raw["rounds"]) < MIN_CALIBRATION_PAIRS:
        raise ValueError(f"{len(raw['rounds'])} A/A rounds, {MIN_CALIBRATION_PAIRS} needed")
    return {
        "protocol_id": raw["protocol_id"],
        "protocol": raw["protocol"],
        "corpus_sha256": raw["corpus_sha256"],
        "floor_pct": FLOOR_PCT,
        "source": {
            "model": raw["model"],
            "rounds": len(raw["rounds"]),
            "calibrated_at": utc_now(),
            **source,
        },
        "points": {
            point: {
                "sigma_pair_pct": round(
                    math.sqrt(statistics.fmean(d * d for d in paired(raw, comparison, point))), 4
                )
            }
            for point in point_names(raw["protocol"])
        },
    }


def load_calibration(path: str | Path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    cal = commands.add_parser("calibrate", help="each point's sigma from an A/A run")
    cal.add_argument("--raw", required=True)
    cal.add_argument("--out", required=True)
    cal.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="a field of `source` (image, gpu)"
    )
    args = parser.parse_args()

    import yaml

    calibration = calibrate(read_json(args.raw), dict(item.split("=", 1) for item in args.set))
    Path(args.out).write_text(
        "# Written by `gates/sweep_verdict.py calibrate` from an A/A run: calibrate again, do not edit.\n"
        + yaml.safe_dump(calibration, sort_keys=False, width=110)
    )
    print(json.dumps({"calibration": args.out, "points": calibration["points"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
