#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The verdict of the rollout sweep: what the paired rounds of runners/rollout_sweep.py say about their two arms.

    sweep_verdict.py calibrate --raw <A/A raw.json> ... --out recipes/sweep_mde_calibration.yaml [--set KEY=VALUE]

Each round gives a point one paired difference d = 100 * ln(candidate tok/s / reference tok/s), in percent; it is
antisymmetric, and for a few percent it is the relative difference. Over n rounds: the mean and its 95% interval. The
verdict states them as relative differences: a d of 40 is 49% faster.

calibrate reads an A/A run (both arms AKLR off) and writes each point's sigma: the root mean square of the paired
differences, whose true mean is zero. The smallest difference n rounds can be held to is

    MDE(n) = max(2.5 * sigma / sqrt(n), floor)

judge() gives every point one of three states:

    GAIN_CONFIRMED   mean >  MDE and the interval's lower end > 0
    REGRESSION       mean < -MDE and the interval's upper end < 0
    INCONCLUSIVE     everything else

The run is as good as its weakest point: a regression when any point regressed, a gain when every point gained,
inconclusive otherwise. It is INVALID, and nothing is concluded, when a round asked for is missing, a server failed,
a point was not validly measured, or the calibration is of another protocol: what is missing is not missing at random,
so the rest is not judged without it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import yaml

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import read_json, sha256_json, utc_now

GAIN, REGRESSION, INCONCLUSIVE, INVALID = "GAIN_CONFIRMED", "REGRESSION", "INCONCLUSIVE", "INVALID"
# two-sided 95% Student t, by degrees of freedom: enough for 11 rounds
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228)
FLOOR_PCT = 0.5
# the sigma of three pairs is within 0.27-1.77 times the true one (95%); of eight, 0.53-1.48
MIN_CALIBRATION_PAIRS = 8


def protocol_id(protocol: dict, corpus_sha256: str) -> str:
    """What a run and a calibration must share for the calibration's sigma to be the run's noise."""
    return sha256_json({"protocol": protocol, "corpus": corpus_sha256})[:16]


def point_names(protocol: dict) -> list[str]:
    return [f"decode_bs{bs}" for bs in protocol["decode_bs"]] + [p["name"] for p in protocol["prefill"]]


def merged(parts: list[dict]) -> dict:
    """The raw files of the cards that shared one sweep, as one."""
    first, *others = ({k: v for k, v in part.items() if k not in ("asked", "rounds")} for part in parts)
    if any(other != first for other in others):
        raise ValueError("the raw files are not of one sweep: their protocol, corpus, model or arms differ")
    asked, rounds = ([found for part in parts for found in part[name]] for name in ("asked", "rounds"))
    return {**first, "asked": asked, "rounds": rounds}


def speeds(raw: dict, point: str) -> dict[str, list[float]]:
    """Each arm's tok/s at a point, a round, the reference arm first."""
    launches = [launch for round_ in raw["rounds"] for launch in round_["launches"]]
    return {
        arm: [launch["values_tok_s"][point] for launch in launches if launch["arm"] == arm]
        for arm in raw["arms"]
    }


def paired(tok_s: dict[str, list[float]]) -> list[float]:
    """The difference in every round, percent, of the second arm over the first."""
    reference, candidate = tok_s.values()
    return [100.0 * math.log(b / a) for a, b in zip(reference, candidate)]


def relative(log_pct: float) -> float:
    return round(100.0 * math.expm1(log_pct / 100.0), 4)


def judge_point(tok_s: dict[str, list[float]], sigma_pct: float, floor_pct: float) -> dict:
    diffs = paired(tok_s)
    n, delta, sd = len(diffs), statistics.fmean(diffs), statistics.stdev(diffs)
    half = T975[n - 2] * sd / math.sqrt(n)
    low, high, mde = delta - half, delta + half, max(2.5 * sigma_pct / math.sqrt(n), floor_pct)
    state = INCONCLUSIVE
    if delta > mde and low > 0:
        state = GAIN
    elif delta < -mde and high < 0:
        state = REGRESSION
    return {
        "state": state,
        "tok_s": {arm: statistics.median(values) for arm, values in tok_s.items()},
        "delta_pct": relative(delta),
        "ci_lo_pct": relative(low),
        "ci_hi_pct": relative(high),
        "mde_pct": relative(mde),
        # well above 1: the run was not measured under the calibration's conditions
        "noise_ratio": round(sd / sigma_pct, 2),
    }


def incomplete(raw: dict) -> list[str]:
    """Why the file is not a whole measurement (empty: it is)."""
    problems = []
    if missing := sorted(set(raw["asked"]) - {round_["round"] for round_ in raw["rounds"]}):
        problems.append(f"rounds {missing} were asked for and are not in the file")
    for round_ in raw["rounds"]:
        launches = {launch["arm"]: launch for launch in round_["launches"]}
        for arm in raw["arms"]:
            where, launch = f"round {round_['round']} arm {arm}", launches.get(arm)
            if launch is None:
                problems.append(f"{where} was not started")
            elif not launch["ok"]:
                problems.append(f"{where}: the server failed: {launch['error']}"[:300])
            elif launch["invalid_points"]:
                problems.append(f"{where}: not validly measured: {launch['invalid_points']}")
    return problems


def judge(raw: dict, calibration: dict, *, min_rounds: int) -> dict:
    """The verdict of a raw file: {state, problems, points}."""
    problems = incomplete(raw)
    if raw["protocol_id"] != calibration["protocol_id"]:
        problems.append(
            f"the run's protocol {raw['protocol_id']} is not the calibration's {calibration['protocol_id']}: its sigma "
            "is not this run's noise; calibrate again"
        )
    if len(raw["rounds"]) < min_rounds:
        problems.append(f"{len(raw['rounds'])} rounds, {min_rounds} needed")
    if problems:
        return {"state": INVALID, "problems": problems, "points": {}}
    points = {
        point: judge_point(
            speeds(raw, point), calibration["points"][point]["sigma_pair_pct"], calibration["floor_pct"]
        )
        for point in point_names(raw["protocol"])
    }
    states = {point["state"] for point in points.values()}
    state = REGRESSION if REGRESSION in states else GAIN if states == {GAIN} else INCONCLUSIVE
    return {"state": state, "problems": [], "points": points}


def calibrate(raw: dict, source: dict[str, str]) -> dict:
    """The calibration of an A/A run. `source` says where it was measured (image, gpu, ...)."""
    first, second = ({k: v for k, v in arm.items() if k != "name"} for arm in raw["arms"].values())
    if first != second:
        raise ValueError(f"not an A/A run: its arms {', '.join(raw['arms'])} are not of one configuration")
    if problems := incomplete(raw):
        raise ValueError(f"the A/A run is not a whole measurement, measure it again: {problems}")
    if len(raw["rounds"]) < MIN_CALIBRATION_PAIRS:
        raise ValueError(f"{len(raw['rounds'])} A/A rounds, {MIN_CALIBRATION_PAIRS} needed")

    def sigma(point: str) -> float:
        return round(math.sqrt(statistics.fmean(d * d for d in paired(speeds(raw, point)))), 4)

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
        "points": {point: {"sigma_pair_pct": sigma(point)} for point in point_names(raw["protocol"])},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    cal = commands.add_parser("calibrate", help="each point's sigma from an A/A run")
    cal.add_argument("--raw", required=True, nargs="+", help="the A/A run, a file a card")
    cal.add_argument("--out", required=True)
    cal.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="a field of `source` (image, gpu)"
    )
    args = parser.parse_args()
    source = dict(item.split("=", 1) for item in args.set)
    calibration = calibrate(merged([read_json(path) for path in args.raw]), source)
    Path(args.out).write_text(
        "# Written by `gates/sweep_verdict.py calibrate` from an A/A run: calibrate again, do not edit.\n"
        + yaml.safe_dump(calibration, sort_keys=False, width=110)
    )
    print(json.dumps({"calibration": args.out, "points": calibration["points"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
