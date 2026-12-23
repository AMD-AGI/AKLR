# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/sweep_verdict.py on made-up rounds: what is a gain, a regression, and no measurement."""

import math

import pytest
from rl_e2e.gates import sweep_verdict

CALIBRATION = {"protocol_id": "p", "floor_pct": 0.5, "points": {"decode_bs1": {"sigma_pair_pct": 0.8}}}
GAINED = [3.0, 3.4, 2.8, 3.1]


def sweep(diffs: list[float], *, role: str = "global") -> dict:
    """A raw file whose candidate is faster than its reference by the given percent, a round."""

    def launch(arm: str, speed: float) -> dict:
        return {"arm": arm, "ok": True, "invalid_points": {}, "values_tok_s": {"decode_bs1": speed}}

    return {
        "protocol": {"decode_bs": [1], "prefill": []}, "protocol_id": "p", "corpus_sha256": "c", "model": "m",
        "arms": {name: {"name": name, "enable": False} for name in ("ref", "cand")},
        "comparisons": [{"role": role, "reference": "ref", "candidate": "cand"}],
        "rounds": [{"round": r, "launches": [launch("ref", 1000.0), launch("cand", 1000.0 * math.exp(diff / 100))]}
                   for r, diff in enumerate(diffs)],
        "segments": [{"first_round": 0, "rounds": len(diffs)}],
    }  # fmt: skip


@pytest.mark.parametrize(
    ("diffs", "sigma", "state"),
    [
        (GAINED, 0.8, "GAIN_CONFIRMED"),
        ([-d for d in GAINED], 0.8, "REGRESSION"),
        ([0.4, 0.5, 0.45, 0.42], 0.8, "INCONCLUSIVE"),  # under the MDE, though its interval excludes zero
        ([0.3, 5.5, 1.0, 5.2], 0.8, "INCONCLUSIVE"),  # over the MDE, and its interval spans zero
        (GAINED, 3.0, "INCONCLUSIVE"),
    ],
)
def test_a_point_needs_its_mean_beyond_the_mde_and_its_interval_beyond_zero(diffs, sigma, state):
    assert sweep_verdict.judge_point(diffs, sigma, 0.5)["state"] == state


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda raw: raw["rounds"].pop(), "rounds [3] were asked for"),
        (lambda raw: raw["rounds"][1]["launches"].pop(), "round 1 arm cand was not started"),
        (
            lambda raw: raw["rounds"][1]["launches"][1].update(ok=False, error="the server exited"),
            "the server exited",
        ),
        (
            lambda raw: raw["rounds"][1]["launches"][1].update(invalid_points={"decode_bs1": ["1.8 s"]}),
            "not validly measured",
        ),
        (
            lambda raw: raw.update(rounds=raw["rounds"][:2], segments=[{"first_round": 0, "rounds": 2}]),
            "3 needed",
        ),
        (lambda raw: raw.update(protocol_id="q"), "not the calibration's"),
    ],
)
def test_a_run_that_is_not_a_whole_measurement_is_invalid(damage, problem):
    raw = sweep(GAINED)
    damage(raw)
    verdict = sweep_verdict.judge(raw, CALIBRATION, min_rounds=3, checks={})
    assert verdict["outcome"] == "invalid" and problem in verdict["problems"][0]


def test_sigma_is_the_root_mean_square_of_eight_a_a_pairs():
    diffs = [0.6, -0.9, 0.3, -0.5, 1.1, -0.2, 0.4, -0.7]
    found = sweep_verdict.calibrate(sweep(diffs, role="aa"), {})["points"]["decode_bs1"]["sigma_pair_pct"]
    assert found == pytest.approx(math.sqrt(sum(d * d for d in diffs) / 8), abs=1e-4)
    with pytest.raises(ValueError, match="not an A/A run"):
        sweep_verdict.calibrate(sweep(diffs), {})
