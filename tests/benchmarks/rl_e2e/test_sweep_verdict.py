# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/sweep_verdict.py on made-up rounds: what is a gain, a regression, and no measurement."""

import math

import pytest
from rl_e2e.gates import sweep_verdict

GAINED, LOST = [3.0, 3.4, 2.8, 3.1], [-3.0, -3.4, -2.8, -3.1]


def sweep(*points: list[float]) -> dict:
    """A raw file of the points decode_bs1, decode_bs2, ..., each with how many percent its second arm is faster than
    its first, a round."""
    names = [f"decode_bs{i}" for i in range(1, len(points) + 1)]

    def launch(arm: str, faster: tuple[float, ...]) -> dict:
        speeds = {name: 1000.0 * math.exp(diff / 100) for name, diff in zip(names, faster)}
        return {"arm": arm, "ok": True, "invalid_points": {}, "values_tok_s": speeds}

    return {
        "protocol": {"decode_bs": range(1, len(points) + 1), "prefill": []},
        "protocol_id": "p",
        "corpus_sha256": "c",
        "model": "m",
        "arms": {name: {"name": name, "enable": False} for name in ("ref", "cand")},
        "asked": list(range(len(points[0]))),
        "rounds": [
            {"round": i, "launches": [launch("ref", (0.0,) * len(diffs)), launch("cand", diffs)]}
            for i, diffs in enumerate(zip(*points))
        ],
    }


def judge(raw: dict, sigma: float = 0.8) -> dict:
    points = {f"decode_bs{i}": {"sigma_pair_pct": sigma} for i in (1, 2)}
    return sweep_verdict.judge(raw, {"protocol_id": "p", "floor_pct": 0.5, "points": points}, min_rounds=3)


@pytest.mark.parametrize(
    ("points", "sigma", "state"),
    [
        ([GAINED], 0.8, "GAIN_CONFIRMED"),
        ([LOST], 0.8, "REGRESSION"),
        ([GAINED, LOST], 0.8, "REGRESSION"),  # as good as its weakest point
        ([[0.4, 0.5, 0.45, 0.42]], 0.8, "INCONCLUSIVE"),  # under the MDE, though its interval excludes zero
        ([[0.3, 5.5, 1.0, 5.2]], 0.8, "INCONCLUSIVE"),  # over the MDE, and its interval spans zero
        ([GAINED], 3.0, "INCONCLUSIVE"),
    ],
)
def test_a_point_needs_its_mean_beyond_the_mde_and_its_interval_beyond_zero(points, sigma, state):
    assert judge(sweep(*points), sigma)["state"] == state


def test_a_verdict_states_how_much_faster_the_second_arm_is():
    point = judge(sweep([100 * math.log(1.5)] * 3))["points"]["decode_bs1"]
    assert (point["delta_pct"], point["ci_lo_pct"], point["tok_s"]["cand"]) == pytest.approx((50, 50, 1500))


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda raw: raw["rounds"].pop(), "rounds [3] were asked for"),
        (lambda raw: raw["rounds"][1]["launches"].pop(), "round 1 arm cand was not started"),
        (lambda raw: raw["rounds"][1]["launches"][1].update(ok=False, error="it exited"), "it exited"),
        (
            lambda raw: raw["rounds"][1]["launches"][1].update(invalid_points={"decode_bs1": ["1.8 s"]}),
            "1.8 s",
        ),
        (lambda raw: raw.update(rounds=raw["rounds"][:2], asked=[0, 1]), "2 rounds, 3 needed"),
        (lambda raw: raw.update(protocol_id="q"), "not the calibration's"),
    ],
)
def test_a_run_that_is_not_a_whole_measurement_is_invalid(damage, problem):
    raw = sweep(GAINED)
    damage(raw)
    verdict = judge(raw)
    assert verdict["state"] == "INVALID" and problem in verdict["problems"][0]


def test_the_raw_files_of_two_protocols_are_not_merged():
    with pytest.raises(ValueError, match="not of one sweep"):
        sweep_verdict.merged([sweep(GAINED), sweep(GAINED) | {"protocol_id": "q"}])


def test_sigma_is_the_root_mean_square_of_eight_a_a_pairs():
    diffs = [0.6, -0.9, 0.3, -0.5, 1.1, -0.2, 0.4, -0.7]
    raw = sweep(diffs)
    found = sweep_verdict.calibrate(raw, {})["points"]["decode_bs1"]["sigma_pair_pct"]
    assert found == pytest.approx(math.sqrt(sum(d * d for d in diffs) / 8), abs=1e-4)
    raw["arms"]["cand"]["enable"] = True
    with pytest.raises(ValueError, match="not an A/A run"):
        sweep_verdict.calibrate(raw, {})
