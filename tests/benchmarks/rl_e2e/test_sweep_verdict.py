# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Ruler A on a CPU: the three-state verdict of gates/sweep_verdict.py on rounds written as
runners/rollout_sweep_abba.py writes them, the A/A calibration, and the runner itself against tests/benchmarks/rl_e2e/fakes'
stand-in for an SGLang server.

    python3 -m pytest tests/benchmarks/rl_e2e/test_sweep_verdict.py -q
"""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"

from rl_e2e.gates import gate_common
from rl_e2e.gates import sweep_verdict as sv
from rl_e2e.runners import rollout_sweep_abba as sweep

GAIN, REGRESSION, INCONCLUSIVE, INVALID = sv.GAIN, sv.REGRESSION, sv.INCONCLUSIVE, sv.INVALID
PROTOCOL = {
    "decode_bs": [32, 1],
    "ctx_tokens": 3072,
    "n1": 128,
    "n2": 768,
    "prefill": [{"name": "prefill_4k", "prompt_tokens": 4096, "requests": 64}],
    "min_window_s": 2.0,
    "temperature": 1.0,
    "routing_replay": True,
    "warmup_passes": 1,
    "reps": 2,
}
POINTS = ("decode_bs32", "decode_bs1", "prefill_4k")
BASE = {"decode_bs32": 3000.0, "decode_bs1": 240.0, "prefill_4k": 88000.0}
OFF = {"enable": False, "aklr_src": "", "measured_dir": "", "disable": "", "aiter_mode": "image", "env": {}}


def raw_of(deltas: dict[str, dict[str, list[float]]], *, segments: int = 1, arms: tuple[str, ...] = ("ref", "cand"),
           failed: tuple[tuple[int, str], ...] = (), comparisons=None) -> dict:  # fmt: skip
    """A raw file whose arm `name` is, at point p in round r, BASE[p] * exp(deltas[name][p][r] / 100); an arm or
    a point left out of `deltas` is at BASE."""
    rounds = max(len(v) for by_point in deltas.values() for v in by_point.values())
    out = []
    for r in range(rounds):
        order = sweep.round_order(list(arms), r)
        launches = []
        for position, arm in enumerate(order):
            values = {
                p: BASE[p] * math.exp(deltas.get(arm, {}).get(p, [0.0] * rounds)[r] / 100.0) for p in POINTS
            }
            ok = (r, arm) not in failed
            launches.append({"arm": arm, "position": position, "ok": ok, "values_tok_s": values if ok else {},
                             "invalid_points": {}, **({} if ok else {"error": "server exited with 1"})})  # fmt: skip
        out.append({"round": r, "order": order, "launches": launches})
    return {
        "tool": "rollout_sweep_abba",
        "raw_version": 1,
        "protocol": PROTOCOL,
        "corpus_sha256": "c" * 64,
        "protocol_id": "p" * 16,
        "arms": {name: {"name": name, **OFF} for name in arms},
        "comparisons": comparisons if comparisons is not None else [
            {"role": "incremental", "reference": arms[0], "candidate": arms[1]}
        ],
        "rounds": out,
        "segments": [{"first_round": 0, "rounds": rounds}] * segments,
    }  # fmt: skip


def calibration(sigma: float = 0.8, floor: float = 0.5) -> dict:
    return {
        "calibration_version": 1,
        "protocol_id": "p" * 16,
        "floor_pct": floor,
        "points": {p: {"sigma_pair_pct": sigma} for p in POINTS},
    }


def state_of(diffs_pct: list[float], sigma: float = 0.8, floor: float = 0.5) -> dict:
    return sv.judge_point(
        [d / 100.0 for d in diffs_pct], [], {"sigma_pair_pct": sigma, "floor_pct": floor}, 3
    )


# --- the three states -------------------------------------------------------------------------------------


def test_a_gain_is_a_mean_above_mde_with_an_interval_above_zero():
    point = state_of([3.0, 3.4, 2.8, 3.1])
    assert point["state"] == GAIN
    assert point["delta_pct"] > point["mde_pct"] and point["ci_lo_pct"] > 0
    assert point["mde_pct"] == pytest.approx(2.5 * 0.8 / 2)


def test_a_regression_is_a_mean_below_minus_mde_with_an_interval_below_zero():
    point = state_of([-3.0, -3.4, -2.8, -3.1])
    assert point["state"] == REGRESSION
    assert point["delta_pct"] < -point["mde_pct"] and point["ci_hi_pct"] < 0


def test_a_mean_within_mde_is_inconclusive_though_its_interval_excludes_zero():
    point = state_of([0.4, 0.5, 0.45, 0.42])
    assert point["ci_lo_pct"] > 0 and point["delta_pct"] < point["mde_pct"]
    assert (point["state"], point["why"]) == (INCONCLUSIVE, "below_mde")


def test_the_designs_example_a_mean_beyond_mde_whose_interval_holds_zero_is_inconclusive():
    """MDE 2%, mean +3%, interval about [-1%, +7%]: not a gain."""
    diffs = [0.3, 5.5, 1.0, 5.2]  # mean 3.0, sd 2.7: t(3) * sd / 2 = 4.4
    point = state_of(diffs, sigma=1.6)
    assert point["mde_pct"] == pytest.approx(2.0)
    assert point["delta_pct"] == pytest.approx(3.0, abs=0.05)
    assert point["ci_lo_pct"] < 0 < point["ci_hi_pct"]
    assert (point["state"], point["why"]) == (INCONCLUSIVE, "ci_spans_zero")
    mirrored = state_of([-d for d in diffs], sigma=1.6)
    assert (mirrored["state"], mirrored["why"]) == (INCONCLUSIVE, "ci_spans_zero")


def test_the_states_exclude_each_other_and_leave_nothing_out():
    """Over a grid of means, spreads and round counts: exactly one state, by the stated rule; and what is a gain
    of B over A is a regression of A over B."""
    seen = set()
    for mean, spread, n in itertools.product(
        (-6.0, -2.1, -1.0, -0.4, 0.0, 0.4, 1.0, 2.1, 6.0), (0.0, 0.05, 0.5, 2.0, 8.0), (3, 4, 6, 9)
    ):
        offsets = [spread * (2 * i / (n - 1) - 1) for i in range(n)]
        logs = [math.log1p(mean / 100.0) + o / 100.0 for o in offsets]
        point = sv.judge_point(logs, [], {"sigma_pair_pct": 0.8, "floor_pct": 0.5}, 3)
        gain = point["delta_pct"] > point["mde_pct"] and point["ci_lo_pct"] > 0
        regression = point["delta_pct"] < -point["mde_pct"] and point["ci_hi_pct"] < 0
        assert not (gain and regression)
        assert point["state"] == (GAIN if gain else REGRESSION if regression else INCONCLUSIVE)
        swapped = sv.judge_point([-x for x in logs], [], {"sigma_pair_pct": 0.8, "floor_pct": 0.5}, 3)
        assert (
            swapped["state"]
            == {GAIN: REGRESSION, REGRESSION: GAIN, INCONCLUSIVE: INCONCLUSIVE}[point["state"]]
        )
        seen.add((point["state"], point["why"] if point["state"] == INCONCLUSIVE else ""))
    assert seen == {
        (GAIN, ""),
        (REGRESSION, ""),
        (INCONCLUSIVE, "below_mde"),
        (INCONCLUSIVE, "ci_spans_zero"),
    }


def test_mde_shrinks_with_the_rounds_down_to_the_floor():
    assert sv.mde_pct(0.8, 4, 0.5) == pytest.approx(1.0)
    assert sv.mde_pct(0.8, 16, 0.5) == pytest.approx(0.5)
    assert sv.mde_pct(0.1, 4, 0.5) == 0.5


# --- a comparison, and the gate ---------------------------------------------------------------------------


def test_a_regression_at_one_point_blocks_whatever_the_other_points_gained():
    raw = raw_of({"cand": {"decode_bs1": [9.8, 10.1, 10.0, 10.2], "decode_bs32": [-3.1, -2.9, -3.3, -3.0]}})
    verdict = sv.judge(raw, calibration())
    comparison = verdict["comparisons"][0]
    assert comparison["points"]["decode_bs1"]["state"] == GAIN
    assert comparison["regressed_points"] == ["decode_bs32"]
    assert (verdict["state"], verdict["outcome"], verdict["blocking"], verdict["pass"]) == (
        REGRESSION, "regression", True, False
    )  # fmt: skip
    assert sv.EXIT[verdict["final"]] == 1


def test_a_change_slower_than_its_base_is_blocked_though_it_is_faster_than_aklr_off():
    """The base is +10% over AKLR off; the change brings that down to +7%. Against AKLR off alone it is a gain."""
    raw = raw_of(
        {
            "base_on": {p: [10.0, 10.2, 9.9, 10.1] for p in POINTS},
            "head_on": {p: [7.0, 7.1, 6.8, 7.2] for p in POINTS},
        },
        arms=("off", "base_on", "head_on"),
        comparisons=[
            {"role": "incremental", "reference": "base_on", "candidate": "head_on"},
            {"role": "global", "reference": "off", "candidate": "head_on"},
        ],
    )
    verdict = sv.judge(raw, calibration())
    by_role = {c["role"]: c["overall"] for c in verdict["comparisons"]}
    assert by_role == {"incremental": REGRESSION, "global": GAIN}
    assert verdict["outcome"] == "regression" and verdict["blocking"]


def test_a_change_slower_than_aklr_off_is_blocked_though_it_gains_on_its_base():
    raw = raw_of(
        {
            "base_on": {p: [-6.0, -6.2, -5.9, -6.1] for p in POINTS},
            "head_on": {p: [-3.0, -3.1, -2.8, -3.2] for p in POINTS},
        },
        arms=("off", "base_on", "head_on"),
        comparisons=[
            {"role": "incremental", "reference": "base_on", "candidate": "head_on"},
            {"role": "global", "reference": "off", "candidate": "head_on"},
        ],
    )
    verdict = sv.judge(raw, calibration())
    assert {c["role"]: c["overall"] for c in verdict["comparisons"]} == {
        "incremental": GAIN,
        "global": REGRESSION,
    }
    assert verdict["outcome"] == "regression"


def with_segments(raw: dict, first: int, added: int) -> dict:
    raw["segments"] = [{"first_round": 0, "rounds": first}, {"first_round": first, "rounds": added}]
    return raw


GAINED, HIGH_VARIANCE, FLAT = [3.0, 3.2, 2.9, 3.1], [0.3, 5.5, 1.0, 5.2], [0.1, -0.2, 0.15, -0.1]


def test_a_gain_at_every_point_passes_at_once():
    verdict = sv.judge(raw_of({"cand": {p: GAINED for p in POINTS}}), calibration())
    assert (verdict["state"], verdict["outcome"], verdict["pass"], verdict["gain_confirmed"]) == (
        GAIN,
        "pass",
        True,
        True,
    )
    assert verdict["unresolved_points"] == [] and sv.EXIT[verdict["final"]] == 0


def test_a_high_variance_result_across_zero_asks_for_one_retest_and_is_never_green_as_a_gain():
    first = raw_of({"cand": {p: HIGH_VARIANCE for p in POINTS}})
    verdict = sv.judge(first, calibration())
    assert verdict["comparisons"][0]["ci_spans_zero_points"] == sorted(POINTS)
    assert (verdict["state"], verdict["outcome"], verdict["needs_retest"]) == (INCONCLUSIVE, "retest", True)
    assert sv.EXIT[verdict["final"]] == 3

    again = raw_of({"cand": {p: HIGH_VARIANCE + [-1.5, 6.5] for p in POINTS}}, segments=2)
    final = sv.judge(again, calibration())
    assert final["comparisons"][0]["points"]["decode_bs32"]["rounds_used"] == 6
    assert (final["state"], final["outcome"], final["pass"], final["gain_confirmed"]) == (
        INCONCLUSIVE, "inconclusive", False, False
    )  # fmt: skip
    assert sv.EXIT[final["final"]] == 2
    assert "not green" in final["label"]


def test_the_retest_is_judged_by_the_same_rule_and_can_confirm_the_gain():
    first = raw_of({"cand": {p: [0.2, 3.6, 0.4, 3.5] for p in POINTS}})
    assert sv.judge(first, calibration())["outcome"] == "retest"
    again = raw_of({"cand": {p: [0.2, 3.6, 0.4, 3.5, 2.0, 1.9] for p in POINTS}}, segments=2)
    final = sv.judge(again, calibration())
    point = final["comparisons"][0]["points"]["decode_bs32"]
    assert point["state"] == GAIN and point["mde_pct"] == pytest.approx(2.5 * 0.8 / math.sqrt(6), abs=1e-3)
    assert (final["outcome"], final["pass"], final["gain_confirmed"]) == ("pass", True, True)


def test_a_gain_at_one_point_does_not_let_an_open_point_through():
    """Decode gains at bs=32; bs=1 is at -2.7% with an interval that still holds zero, before the re-test and
    after it. Judged as a comparison that "gained", the run passed with that point never settled."""
    open_point = [-0.3, -5.5, -1.0, -5.2]
    first = sv.judge(
        raw_of({"cand": {"decode_bs32": GAINED, "decode_bs1": open_point, "prefill_4k": GAINED}}),
        calibration(),
    )
    assert first["comparisons"][0]["gained_points"] == ["decode_bs32", "prefill_4k"]
    assert (first["outcome"], first["pass"], first["gain_confirmed"]) == ("retest", False, False)
    after = with_segments(
        raw_of(
            {
                "cand": {
                    "decode_bs32": GAINED + [3.0, 3.1],
                    "decode_bs1": open_point + [0.5, -4.9],
                    "prefill_4k": GAINED + [3.0, 3.1],
                }
            }
        ),
        4,
        2,
    )
    final = sv.judge(after, calibration())
    bs1 = final["comparisons"][0]["points"]["decode_bs1"]
    assert bs1["state"] == INCONCLUSIVE and bs1["ci_lo_pct"] < 0 < bs1["ci_hi_pct"]
    assert (
        final["comparisons"][0]["overall"] == INCONCLUSIVE
    )  # a comparison gained only where every point did
    assert (final["state"], final["outcome"], final["pass"], final["gain_confirmed"]) == (
        INCONCLUSIVE,
        "inconclusive",
        False,
        False,
    )
    assert [u["point"] for u in final["unresolved_points"]] == ["decode_bs1"] and sv.EXIT[final["final"]] == 2
    assert final["gained_points"] == ["incremental:decode_bs32", "incremental:prefill_4k"]


def test_a_kernel_that_speeds_decode_up_leaves_prefill_open_and_the_run_not_green():
    """The smoke test's shape: decode gained everywhere, the two prefill points did not move."""
    deltas = {"decode_bs32": GAINED, "decode_bs1": GAINED, "prefill_4k": FLAT}
    assert sv.judge(raw_of({"cand": deltas}), calibration())["outcome"] == "retest"
    final = sv.judge(
        with_segments(raw_of({"cand": {p: d + d[:2] for p, d in deltas.items()}}), 4, 2), calibration()
    )
    assert final["outcome"] == "inconclusive" and [u["why"] for u in final["unresolved_points"]] == [
        "below_mde"
    ]


def test_an_open_point_of_the_global_comparison_counts_as_one_of_the_incremental():
    raw = raw_of(
        {
            "base_on": {p: [1.0, 1.1, 0.9, 1.0] for p in POINTS},
            "head_on": {
                "decode_bs32": [4.0, 4.3, 3.8, 4.1],
                "decode_bs1": [4.0, 4.3, 3.8, 4.1],
                "prefill_4k": [4.0, 0.2, 5.9, 0.5],
            },
        },
        arms=("off", "base_on", "head_on"),
        comparisons=[
            {"role": "incremental", "reference": "base_on", "candidate": "head_on"},
            {"role": "global", "reference": "off", "candidate": "head_on"},
        ],
    )
    first = sv.judge(raw, calibration())
    assert first["outcome"] == "retest"
    assert {(u["role"], u["point"]) for u in first["unresolved_points"]} == {
        ("incremental", "prefill_4k"),
        ("global", "prefill_4k"),
    }
    only_global = sv.judge(
        raw_of(
            {"base_on": {p: [-4.0, -4.3, -3.8, -4.1] for p in POINTS}, "head_on": {p: FLAT for p in POINTS}},
            arms=("off", "base_on", "head_on"),
            segments=2,
            comparisons=[
                {"role": "incremental", "reference": "base_on", "candidate": "head_on"},
                {"role": "global", "reference": "off", "candidate": "head_on"},
            ],
        ),
        calibration(),
    )
    assert {c["role"]: c["overall"] for c in only_global["comparisons"]} == {
        "incremental": GAIN,
        "global": INCONCLUSIVE,
    }
    assert only_global["outcome"] == "inconclusive" and {
        u["role"] for u in only_global["unresolved_points"]
    } == {"global"}


def test_no_difference_is_retested_and_then_not_green_and_a_waiver_is_a_decision_written_beside_it():
    """A change of routes alone: no point moves. The statistics say inconclusive, before and after the re-test;
    passing it is somebody's decision, recorded as one, and the outcome stays what it is."""
    flat = {"cand": {p: FLAT for p in POINTS}}
    waiver = {"policy": "below_mde", "reason": "routes only: no gain is claimed (the pull request's label)"}
    first = sv.judge(raw_of(flat), calibration(), waiver=waiver)
    assert (first["outcome"], first["final"], first["waived"]) == (
        "retest",
        "retest",
        False,
    )  # the re-test comes first
    after = with_segments(raw_of({"cand": {p: FLAT + [0.0, 0.1] for p in POINTS}}), 4, 2)
    plain = sv.judge(after, calibration())
    assert (plain["outcome"], plain["final"], plain["pass"]) == ("inconclusive", "inconclusive", False)
    assert sv.EXIT[plain["final"]] == 2
    waived = sv.judge(after, calibration(), waiver=waiver)
    assert (waived["outcome"], waived["final"], waived["waived"], waived["pass"], waived["gain_confirmed"]) == (
        "inconclusive", "waived", True, False, False
    )  # fmt: skip
    assert (
        sv.EXIT[waived["final"]] == 5
        and len(waived["waiver"]["covers"]) == 3
        and waived["waiver"]["reason"] == waiver["reason"]
    )
    assert "not a statistical pass" in waived["label"]


def test_a_waiver_for_points_within_mde_does_not_cover_one_that_is_across_zero_or_a_regression():
    after = with_segments(raw_of({"cand": {"decode_bs32": HIGH_VARIANCE + [-1.5, 6.5]}}), 4, 2)
    below = sv.judge(after, calibration(), waiver={"policy": "below_mde", "reason": "routes only"})
    assert (below["final"], below["waived"]) == ("inconclusive", False)
    assert below["waiver"]["does_not_cover"] == ["incremental:decode_bs32"]
    assert (
        sv.judge(after, calibration(), waiver={"policy": "all", "reason": "accepted by the owner"})["final"]
        == "waived"
    )
    regressed = with_segments(raw_of({"cand": {"decode_bs32": [-3.0, -3.4, -2.8, -3.1, -3.0, -3.2]}}), 4, 2)
    assert (
        sv.judge(regressed, calibration(), waiver={"policy": "all", "reason": "x"})["final"] == "regression"
    )
    assert (
        sv.judge(after, calibration(), waiver={"policy": "all", "reason": " "})["state"] == INVALID
    )  # no reason
    assert sv.judge(after, calibration(), waiver={"policy": "some", "reason": "x"})["state"] == INVALID


def test_a_waiver_is_about_a_result_that_stayed_open_after_the_gates_one_retest_not_instead_of_it():
    waiver = {"policy": "below_mde", "reason": "routes only"}
    first_only = raw_of({"cand": {p: FLAT for p in POINTS}})
    skipped = sv.judge(first_only, calibration(), waiver=waiver, max_retests=0)
    assert (skipped["retests_done"], skipped["outcome"], skipped["final"], skipped["waived"]) == (
        0,
        "analysis_only",
        "analysis_only",
        False,
    )
    assert (
        skipped["analysis"]["outcome"] == "inconclusive"
        and skipped["gate_grade"] is False
        and not skipped["pass"]
    )
    assert "not a verdict of the gate" in skipped["waiver"]["not_applied"] and sv.EXIT[skipped["final"]] == 6
    # the gate's own count: before the re-test no waiver, after it the waiver applies
    assert sv.judge(first_only, calibration(), waiver=waiver)["final"] == "retest"
    after_one = with_segments(raw_of({"cand": {p: FLAT + [0.0, 0.1] for p in POINTS}}), 4, 2)
    gate = sv.judge(after_one, calibration(), waiver=waiver)
    assert (gate["max_retests"], gate["gate_grade"], gate["final"], gate["waived"]) == (
        1,
        True,
        "waived",
        True,
    )
    assert sv.judge(after_one, calibration(), waiver=waiver, max_retests=2)["final"] == "analysis_only"
    assert sv.judge(after_one, calibration(), max_retests=-1)["state"] == INVALID


def three_segments(deltas: list[float]) -> dict:
    """Rounds 0-2, then two re-tests of two rounds each: a result measured on after the gate's one re-test."""
    raw = raw_of({"cand": {p: deltas for p in POINTS}})
    raw["segments"] = [
        {"first_round": 0, "rounds": 3},
        {"first_round": 3, "rounds": 2},
        {"first_round": 5, "rounds": 2},
    ]
    return raw


def test_a_result_that_stayed_open_is_not_measured_on_until_it_closes():
    """Every point at +0.8% a round, sigma 0.8%: open after 3 rounds (MDE 1.15%), open after the re-test (5 rounds,
    0.89%), and a gain at 7 rounds (0.76%). The second re-test is not the gate's: its file is an analysis."""
    steady = [0.8] * 7
    first = raw_of({"cand": {p: steady[:3] for p in POINTS}})
    assert sv.judge(first, calibration())["outcome"] == "retest"
    second = with_segments(raw_of({"cand": {p: steady[:5] for p in POINTS}}), 3, 2)
    assert sv.judge(second, calibration())["outcome"] == "inconclusive"
    third = sv.judge(three_segments(steady), calibration())
    assert (third["retests_done"], third["gate_grade"], third["outcome"], third["pass"], third["gain_confirmed"]) == (
        2, False, "analysis_only", False, False
    )  # fmt: skip
    assert (
        third["analysis"] == {"state": GAIN, "outcome": "pass"}
        and "2 re-tests" in third["not_gate_grade_because"][0]
    )
    assert sv.EXIT[third["final"]] == 6
    # and no waiver for a file measured twice over, though every point is within MDE
    flat = sv.judge(three_segments([0.0, 0.1, -0.1, 0.0, 0.05, -0.05, 0.0]), calibration(),
                    waiver={"policy": "below_mde", "reason": "routes only"})  # fmt: skip
    assert (flat["final"], flat["waived"]) == ("analysis_only", False)


def test_a_verdict_says_its_format_and_what_it_depended_on():
    raw = raw_of({"cand": {p: GAINED for p in POINTS}})
    held = sv.judge(
        raw, calibration(), checks={"rounds": 0, "traced_starts": 0, "ablated_arm_served_no_target": 0}
    )
    assert held["verdict_version"] == sv.VERDICT_VERSION == 2 and held["outcome"] == "pass"
    assert held["checks"] == {"rounds": 0, "traced_starts": 0, "ablated_arm_served_no_target": 0}
    # the numbers gained, and the arm they were measured against was not what it was called: nothing is concluded
    broken = sv.judge(
        raw, calibration(), checks={"rounds": 0, "traced_starts": 0, "ablated_arm_served_no_target": 64}
    )
    assert (broken["state"], broken["outcome"], broken["pass"], broken["gain_confirmed"]) == (
        INVALID,
        "invalid",
        False,
        False,
    )
    assert "ablated_arm_served_no_target (exit 64)" in broken["problems"][0] and sv.EXIT[broken["final"]] == 4


def invalidate(
    raw: dict, round_index: int, arm: str, point: str, why: str = "window 1.80 s under 2.0 s"
) -> dict:
    launch = next(l for l in raw["rounds"][round_index]["launches"] if l["arm"] == arm)
    del launch["values_tok_s"][point]
    launch["invalid_points"] = {point: [why]}
    return raw


def test_a_point_that_was_not_validly_measured_in_one_round_is_not_left_out_and_the_rest_judged():
    """Four rounds, every point at +3%, and in the fourth the candidate's bs=1 window was 1.80 s: the three
    rounds left are enough to pass. What is left out is not chosen at random; the round is measured again."""
    raw = invalidate(raw_of({"cand": {p: GAINED for p in POINTS}}), 3, "cand", "decode_bs1")
    verdict = sv.judge(raw, calibration())
    assert (verdict["state"], verdict["outcome"], verdict["pass"]) == (INVALID, "invalid", False)
    assert (
        "round 3 arm cand: ['decode_bs1'] not validly measured (window 1.80 s under 2.0 s)"
        in verdict["problems"][0]
    )
    # the same in a re-test: rounds that measured nothing at a point are not the re-test
    again = with_segments(raw_of({"cand": {p: HIGH_VARIANCE + [0.0, 0.0] for p in POINTS}}), 4, 2)
    for index in (4, 5):
        for arm in ("ref", "cand"):
            invalidate(again, index, arm, "decode_bs32")
    assert sv.judge(again, calibration())["state"] == INVALID


def test_a_round_that_was_cut_short_is_resumed_not_judged_without():
    """The last round started one arm and the call was cut (a preempted job): three whole rounds are enough to
    pass, and the fourth was asked for."""
    raw = raw_of({"cand": {p: GAINED for p in POINTS}})
    raw["rounds"][3]["launches"] = [l for l in raw["rounds"][3]["launches"] if l["arm"] == "ref"]
    verdict = sv.judge(raw, calibration())
    assert verdict["state"] == INVALID and "round 3 did not start arm cand" in verdict["problems"][0]
    # the round is not in the file at all
    raw["rounds"] = raw["rounds"][:3]
    verdict = sv.judge(raw, calibration())
    assert (
        verdict["state"] == INVALID
        and "rounds [3] were asked for and are not in the file" in verdict["problems"][0]
    )
    # and a file whose segments do not say what was asked for is not judged either
    assert sv.judge({**raw, "segments": []}, calibration())["state"] == INVALID
    assert sv.judge({**raw, "segments": [{}]}, calibration())["state"] == INVALID


def test_a_regression_can_be_held_to_one_confirmation_before_it_blocks():
    regressed = {"cand": {p: [-3.0, -3.4, -2.8, -3.1] for p in POINTS}}
    assert (
        sv.judge(raw_of(regressed), calibration())["outcome"] == "regression"
    )  # the default: it blocks at once
    first = sv.judge(raw_of(regressed), calibration(), confirm_regression=True)
    assert (first["state"], first["outcome"]) == (REGRESSION, "retest")
    still = with_segments(raw_of({"cand": {p: [-3.0, -3.4, -2.8, -3.1, -2.9, -3.2] for p in POINTS}}), 4, 2)
    assert sv.judge(still, calibration(), confirm_regression=True)["outcome"] == "regression"
    gone = with_segments(raw_of({"cand": {p: [-3.0, -3.4, -2.8, -3.1, 3.3, 2.9] for p in POINTS}}), 4, 2)
    assert sv.judge(gone, calibration(), confirm_regression=True)["outcome"] == "inconclusive"


def test_a_role_the_gate_does_not_know_is_not_judged():
    raw = raw_of({"cand": {p: [0.1, -0.2, 0.15, -0.1] for p in POINTS}})
    verdict = sv.judge(
        raw, calibration(), comparisons=[{"role": "incrementl", "reference": "ref", "candidate": "cand"}]
    )
    assert verdict["state"] == INVALID and "incrementl" in verdict["problems"][0]


def test_a_calibration_or_a_raw_file_that_does_not_read_is_invalid_not_a_regression(tmp_path):
    raw_path, out = tmp_path / "raw.json", tmp_path / "v.json"
    raw_path.write_text(json.dumps(raw_of({"cand": {p: [3.0, 3.2, 2.9, 3.1] for p in POINTS}})))
    tool = [sys.executable, str(ROOT / "gates" / "sweep_verdict.py"), "judge", "--out-json", str(out)]
    done = subprocess.run(
        [*tool, "--raw", str(raw_path), "--calibration", str(tmp_path / "none.yaml")], capture_output=True
    )
    verdict = json.loads(out.read_text())
    assert (
        done.returncode == 4 and verdict["state"] == INVALID and "FileNotFoundError" in verdict["problems"][0]
    )
    done = subprocess.run([*tool, "--raw", str(tmp_path / "none.json"), "--calibration", str(tmp_path / "none.yaml")],
                          capture_output=True)  # fmt: skip
    assert done.returncode == 4


# --- what is not a valid measurement ----------------------------------------------------------------------


def test_a_server_that_failed_is_not_judged_around():
    """Four rounds, one server failed in one of them, the gain steady in the other three: the three alone would
    pass. A server that failed is a crash of the change or a measurement that broke, and either is a result."""
    four = raw_of({"cand": {p: GAINED for p in POINTS}}, failed=((1, "cand"),))
    verdict = sv.judge(four, calibration())
    assert (verdict["state"], verdict["outcome"], verdict["pass"]) == (INVALID, "invalid", False)
    assert "1 server(s) of the run failed" in verdict["problems"][0] and sv.EXIT[verdict["final"]] == 4
    # the round set aside and measured again, and said so in the file: the rounds that stand are judged
    again = raw_of({"cand": {p: GAINED for p in POINTS}})
    again["rounds_rerun"] = [
        {"round": 1, "reason": "another job's server answered on the port", "servers": []}
    ]
    verdict = sv.judge(again, calibration())
    assert verdict["outcome"] == "pass" and verdict["rounds_rerun"][0]["round"] == 1


def test_fewer_rounds_than_the_minimum_are_invalid():
    verdict = sv.judge(raw_of({"cand": {p: [3.0, 3.2] for p in POINTS}}), calibration())
    point = verdict["comparisons"][0]["points"]["decode_bs32"]
    assert point["state"] == INVALID and "2 usable rounds" in point["why"]
    assert (verdict["state"], verdict["outcome"], verdict["pass"]) == (INVALID, "invalid", False)


def test_a_run_of_another_protocol_is_not_judged_with_this_calibrations_sigma():
    raw = raw_of({"cand": {p: [3.0, 3.2, 2.9, 3.1] for p in POINTS}})
    raw["protocol_id"] = "another protocol"
    verdict = sv.judge(raw, calibration())
    assert verdict["state"] == INVALID and "protocol" in verdict["problems"][0]
    # allowed for a smoke test: what the rule gives is kept as an analysis, and nothing passes on another protocol's sigma
    allowed = sv.judge(raw, calibration(), allow_protocol_mismatch=True)
    assert allowed["protocol_mismatch_allowed"] is True and allowed["gate_grade"] is False
    assert (allowed["outcome"], allowed["pass"], allowed["gain_confirmed"]) == ("analysis_only", False, False)
    assert allowed["analysis"] == {"state": GAIN, "outcome": "pass"} and sv.EXIT[allowed["final"]] == 6


def test_a_point_the_calibration_has_no_sigma_for_is_invalid():
    cal = calibration()
    del cal["points"]["prefill_4k"]
    verdict = sv.judge(raw_of({"cand": {p: [3.0, 3.2, 2.9, 3.1] for p in POINTS}}), cal)
    assert verdict["comparisons"][0]["invalid_points"] == ["prefill_4k"]
    assert verdict["state"] == INVALID


def test_the_single_sweep_of_the_g3_pair_of_20261216_is_not_a_measurement_the_gate_judges():
    """One server per arm, once, with no AKLR op served: +7.99% at bs=16 and +2.02% at bs=32 (pure decode tok/s,
    g3_rollout_sweep_aklr_{off,on}_summary.json of the G3 pair of 2026-12-16). One round gives no interval."""
    off = {32: 2950.6, 16: 2079.1, 8: 1397.9, 4: 825.4, 1: 237.6}
    on = {32: 3010.1, 16: 2245.2, 8: 1373.8, 4: 809.5, 1: 242.1}
    assert on[16] / off[16] - 1 == pytest.approx(0.0799, abs=1e-4) and on[32] / off[32] - 1 == pytest.approx(
        0.0202, abs=1e-4
    )
    protocol = {**PROTOCOL, "decode_bs": [32, 16, 8, 4, 1], "prefill": [], "n1": 64, "n2": 128}
    launches = [
        {"arm": arm, "position": i, "ok": True, "invalid_points": {},
         "values_tok_s": {f"decode_bs{bs}": v for bs, v in values.items()}}
        for i, (arm, values) in enumerate((("off", off), ("on", on)))
    ]  # fmt: skip
    raw = {
        "protocol": protocol, "protocol_id": "p" * 16, "segments": [{"first_round": 0, "rounds": 1}],
        "arms": {"off": {"name": "off", **OFF}, "on": {"name": "on", **OFF}},
        "comparisons": [{"role": "global", "reference": "off", "candidate": "on"}],
        "rounds": [{"round": 0, "order": ["off", "on"], "launches": launches}],
    }  # fmt: skip
    cal = {**calibration(), "points": {f"decode_bs{bs}": {"sigma_pair_pct": 0.8} for bs in off}}
    verdict = sv.judge(raw, cal)
    assert verdict["state"] == INVALID and verdict["pass"] is False
    assert all(
        p["state"] == INVALID and "1 usable rounds" in p["why"]
        for p in verdict["comparisons"][0]["points"].values()
    )


# --- the A/A calibration ----------------------------------------------------------------------------------


AA = {"decode_bs32": [0.6, -0.9, 0.3, -0.5, 1.1, -0.2, 0.4, -0.7], "decode_bs1": [0.1, -0.1, 0.2, -0.2, 0.05, 0.0, 0.1, -0.05],
      "prefill_4k": [2.5, -1.9, 3.1, -2.8, 0.4, -2.2, 1.6, -2.4]}  # fmt: skip


def aa_raw() -> dict:
    return raw_of({"off_b": AA}, arms=("off_a", "off_b"),
                  comparisons=[{"role": "aa", "reference": "off_a", "candidate": "off_b"}])  # fmt: skip


def test_sigma_is_the_root_mean_square_of_the_a_a_pairs_and_mde_follows_from_it():
    cal = sv.calibrate(aa_raw(), floor_pct=0.5)
    for point, diffs in AA.items():
        entry = cal["points"][point]
        assert entry["sigma_pair_pct"] == pytest.approx(
            math.sqrt(sum(d * d for d in diffs) / len(diffs)), abs=1e-3
        )
        assert entry["n_pairs"] == 8
        assert entry["mde_pct_by_rounds"][4] == pytest.approx(
            max(2.5 * entry["sigma_pair_pct"] / 2, 0.5), abs=1e-3
        )
    assert cal["points"]["decode_bs1"]["mde_pct_by_rounds"][4] == 0.5  # the floor
    target = cal["design_target"]
    assert target["sigma_under_1pct"] == ["decode_bs1", "decode_bs32"] and target["sigma_2pct_or_more"] == [
        "prefill_4k"
    ]
    assert cal["protocol_id"] == "p" * 16


def test_the_calibration_file_is_read_back_and_an_a_a_run_judged_by_it_gates_nothing(tmp_path):
    raw_path, cal_path, out = tmp_path / "aa.json", tmp_path / "cal.yaml", tmp_path / "v.json"
    raw_path.write_text(json.dumps(aa_raw()))
    tool = [sys.executable, str(ROOT / "gates" / "sweep_verdict.py")]
    assert (
        subprocess.run([*tool, "calibrate", "--raw", str(raw_path), "--out", str(cal_path)]).returncode == 0
    )
    cal = sv.load_calibration(str(cal_path))
    assert cal["points"]["prefill_4k"]["n_pairs"] == 8
    done = subprocess.run(
        [*tool, "judge", "--raw", str(raw_path), "--calibration", str(cal_path), "--out-json", str(out)]
    )
    verdict = json.loads(out.read_text())
    assert done.returncode == 0 and verdict["outcome"] == "aa_only" and verdict["aa_false_positives"] == []
    assert (
        verdict["pass"] is False and verdict["gain_confirmed"] is False
    )  # nothing is gated, and nothing is confirmed
    assert all(p["state"] == INCONCLUSIVE for p in verdict["comparisons"][0]["points"].values())


def test_a_sigma_needs_eight_pairs_and_names_no_host():
    raw = aa_raw()
    raw["rounds"] = raw["rounds"][:6]
    few = sv.calibrate(raw, floor_pct=0.5)
    assert all("6 usable pairs, 8 needed" in p["error"] for p in few["points"].values())
    assert sv.calibrate(raw, floor_pct=0.5, min_pairs=6)["points"]["decode_bs32"]["n_pairs"] == 6
    raw = aa_raw()
    raw["segments"] = [{"first_round": 0, "rounds": 8, "host": "node-17", "gpu": 0}]
    assert "node-17" not in json.dumps(sv.calibrate(raw, floor_pct=0.5))


def test_two_arms_that_differ_are_not_an_a_a_run():
    raw = aa_raw()
    raw["arms"]["off_b"]["env"] = {"SOMETHING": "1"}
    with pytest.raises(ValueError, match="not the same configuration"):
        sv.calibrate(raw, floor_pct=0.5)
    with pytest.raises(ValueError, match="no aa comparison"):
        sv.calibrate(raw_of({"cand": AA}), floor_pct=0.5)


# --- the runner ---------------------------------------------------------------------------------------------


def test_the_rounds_alternate_which_arm_starts_first():
    assert [sweep.round_order(["a", "b"], i) for i in range(4)] == [
        ["a", "b"],
        ["b", "a"],
        ["b", "a"],
        ["a", "b"],
    ]
    for names in (["a", "b"], ["a", "b", "c"]):
        orders = [sweep.round_order(names, i) for i in range(2 * len(names))]
        for position in range(len(names)):
            assert sorted(o[position] for o in orders) == sorted(names * 2)


def test_an_arm_is_named_and_configured_on_the_command_line():
    arm = sweep.parse_arm(
        "head_on:on,aklr_src=/w/aklr,measured_dir=/w/overlay,aiter_mode=stack,disable=a@1.0+b@1.0"
    )
    assert (arm["enable"], arm["aklr_src"], arm["measured_dir"], arm["aiter_mode"], arm["disable"]) == (
        True, "/w/aklr", "/w/overlay", "stack", "a@1.0,b@1.0"
    )  # fmt: skip
    assert sweep.parse_arm("off:off")["enable"] is False
    for bad in (
        "off",
        "x:maybe",
        "on_arm:on",
        "off:off,measured_dir=/w/overlay",
        "a:on,aklr_src=/w,colour=red",
    ):
        with pytest.raises(ValueError):
            sweep.parse_arm(bad)


def test_the_corpus_is_fixed_and_of_exact_lengths():
    corpus, digest = sweep.build_corpus(None, PROTOCOL)
    again, digest_again = sweep.build_corpus(None, PROTOCOL)
    assert digest == digest_again and corpus == again
    assert len(corpus["decode"]) == 32 and {len(p) for p in corpus["decode"]} == {3072}
    assert len(corpus["prefill_4k"]) == 64 and {len(p) for p in corpus["prefill_4k"]} == {4096}
    assert len({tuple(p[:16]) for p in corpus["decode"]}) == 32  # no two prompts share their opening
    other = sweep.protocol_id({**PROTOCOL, "n2": 512}, digest)
    assert other != sweep.protocol_id(PROTOCOL, digest)


def test_an_arm_runs_under_its_own_switches_not_the_callers(tmp_path):
    checkout, site = tmp_path / "aklr_checkout", tmp_path / "site"
    (checkout / "aklr").mkdir(parents=True)
    (checkout / "aklr" / "__init__.py").write_text("")
    (site / "aklr-0.1.dev0.dist-info").mkdir(parents=True)
    stack = tmp_path / "stack_site"
    (stack / "aiter").mkdir(parents=True)
    (stack / "aklr-0.1.dev0.dist-info").mkdir()
    inherited = {
        "AKLR_AITER_PLUGIN": "1", "AKLR_MEASURED_DIR": "/somewhere", "SGLANG_PLUGINS": "aklr", "HOME": "/h",
        "PYTHONPATH": os.pathsep.join([str(checkout), str(site), str(stack), "/elsewhere"]),
    }  # fmt: skip
    off = gate_common.arm_environ(gate_common.aklr_env(False, tmp_path), inherited)
    assert not any(k.startswith("AKLR_") for k in off) and off["SGLANG_PLUGINS"] == "sgl_amd_mono"
    # the checkout and the directory of AKLR's dist-info alone are dropped; a site that holds AITER too is kept
    assert off["PYTHONPATH"].split(os.pathsep) == [str(stack), "/elsewhere"] and off["HOME"] == "/h"
    on = gate_common.arm_environ(
        gate_common.aklr_env(True, tmp_path, measured_dir="/overlay", aiter_mode="stack",
                             trace="", export=False), inherited)  # fmt: skip
    assert (on["AKLR_MEASURED_DIR"], on["AKLR_AITER_PLUGIN"]) == ("/overlay", "1")
    assert "AKLR_BOOT_ID" not in on and "AKLR_TRACE_UNKEYED" not in on
    assert "AKLR_TRACE" not in on and "AKLR_EXPORT" not in on and str(checkout) in on["PYTHONPATH"]
    assert "AKLR_AITER_PLUGIN" not in gate_common.arm_environ(gate_common.aklr_env(True, tmp_path), inherited)


def free_port() -> int:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def run_sweep(
    tmp_path: Path, port: int, *arguments: str, env: dict | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "runners" / "rollout_sweep_abba.py"), "--model-path", "/no/model", "--tokenizer",
         "none", "--work-dir", str(tmp_path / "work"), "--out", str(tmp_path / "raw.json"), "--port", str(port),
         "--n1", "20", "--n2", "120", "--decode-bs", "4,1", "--ctx-tokens", "64", "--prefill", "prefill_s:2048:8",
         "--min-window-s", "0.04", "--reps", "2", *arguments],
        env={**os.environ, "RL_BENCH_SERVER_POLL_S": "0.05", "PYTHONPATH": str(Path(__file__).resolve().parent / "fakes"),
             **(env or {})},
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip


SLOW = "env=FAKE_MS_PER_STEP=1.0+FAKE_PREFILL_TOK_S=20000"
FAST = "env=FAKE_MS_PER_STEP=0.8+FAKE_PREFILL_TOK_S=20000"


def test_the_runner_measures_paired_rounds_of_fresh_servers_and_the_gate_reads_them(tmp_path):
    """Against the stand-in server: a candidate 25% faster at decode and no faster at prefill."""
    port = free_port()
    aklr = tmp_path / "aklr_head"
    (aklr / "aklr").mkdir(parents=True)
    (aklr / "aklr" / "__init__.py").write_text("")
    done = run_sweep(tmp_path, port, "--arm", f"off:off,{SLOW}", "--arm", f"head_on:on,aklr_src={aklr},{FAST}",
                     "--compare", "global:off:head_on", "--rounds", "3", "--evidence-arm", "head_on")  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    raw = json.loads((tmp_path / "raw.json").read_text())
    assert [r["order"] for r in raw["rounds"]] == [["off", "head_on"], ["head_on", "off"], ["head_on", "off"]]
    launches = [launch for r in raw["rounds"] for launch in r["launches"]]
    assert len(launches) == 6 and all(launch["ok"] and len(launch["passes"]) == 2 for launch in launches)
    assert len({launch["log"] for launch in launches}) == 6  # a server a launch
    on_log = Path(next(launch["log"] for launch in launches if launch["arm"] == "head_on")).read_text()
    off_log = Path(next(launch["log"] for launch in launches if launch["arm"] == "off")).read_text()
    assert "aklr hooks 8" in on_log and "AKLR_TRACE" not in on_log.split("ENV:")[1].splitlines()[0]  # quiet
    assert "aklr hooks" not in off_log and '"SGLANG_PLUGINS": "sgl_amd_mono"' in off_log
    evidence = raw["evidence_launch"]
    assert evidence["traced"] and evidence["started_at"] > 0
    traced_env = Path(evidence["log"]).read_text().split("ENV:")[1].splitlines()[0]
    assert (
        '"AKLR_TRACE": "all"' in traced_env
        and "AKLR_TRACE_UNKEYED" not in traced_env
        and "AKLR_BOOT_ID" not in traced_env
    )

    cal = {"calibration_version": 1, "protocol_id": raw["protocol_id"], "floor_pct": 0.5,
           "points": {p: {"sigma_pair_pct": 4.0} for p in ("decode_bs4", "decode_bs1", "prefill_s")}}  # fmt: skip
    verdict = sv.judge(raw, cal)
    points = verdict["comparisons"][0]["points"]
    assert points["decode_bs4"]["state"] == GAIN
    assert 15 < points["decode_bs4"]["delta_pct"] < 30  # ln 1.25 = 22.3%, on windows of a tenth of a second
    assert points["decode_bs1"]["state"] == GAIN and points["prefill_s"]["state"] != REGRESSION
    # decode gained and prefill did not move: the point left open asks for the re-test
    assert "global:decode_bs4" in verdict["gained_points"] and verdict["outcome"] in ("retest", "pass")

    more = run_sweep(tmp_path, port, "--arm", f"off:off,{SLOW}", "--arm", f"head_on:on,aklr_src={aklr},{FAST}",
                     "--rounds", "1", "--append")  # fmt: skip
    assert more.returncode == 0, more.stdout + more.stderr
    raw = json.loads((tmp_path / "raw.json").read_text())
    assert (
        len(raw["rounds"]) == 4
        and raw["rounds"][3]["order"] == ["off", "head_on"]
        and len(raw["segments"]) == 2
    )
    assert sv.judge(raw, cal)["retests_done"] == 1
    other = run_sweep(tmp_path, port, "--arm", f"off:off,{SLOW}", "--arm", f"head_on:on,aklr_src={aklr},{FAST}",
                      "--rounds", "1", "--append", "--n2", "200")  # fmt: skip
    assert other.returncode == 64  # another protocol is not appended to this file
    # the same path, and the checkout in it is another commit's: its rounds are not continued either
    (aklr / "aklr" / "__init__.py").write_text("# another commit\n")
    moved = run_sweep(tmp_path, port, "--arm", f"off:off,{SLOW}", "--arm", f"head_on:on,aklr_src={aklr},{FAST}",
                      "--rounds", "1", "--append")  # fmt: skip
    assert moved.returncode == 64 and "what the arms' checkouts and measured directories hold" in moved.stderr
    assert len(json.loads((tmp_path / "raw.json").read_text())["rounds"]) == 4


def test_rounds_are_bound_to_the_overlays_contents_and_to_the_callers_fingerprint(tmp_path):
    aklr, overlay = tmp_path / "aklr_head", tmp_path / "overlay"
    (aklr / "aklr").mkdir(parents=True)
    (aklr / "aklr" / "__init__.py").write_text("")
    overlay.mkdir()
    (overlay / "schema.json").write_text('{"speedup": 1.2}')
    arms = ("--arm", f"off:off,{SLOW}", "--arm", f"head_on:on,aklr_src={aklr},measured_dir={overlay},{FAST}")
    port = free_port()
    assert run_sweep(tmp_path, port, *arms, "--rounds", "1", "--fingerprint", "inputs-1").returncode == 0
    raw = json.loads((tmp_path / "raw.json").read_text())
    assert raw["fingerprint"] == "inputs-1" and len(raw["arm_identity"]["head_on"]["measured_sha256"]) == 64
    assert raw["arm_identity"]["off"] == {}
    other = run_sweep(tmp_path, port, *arms, "--rounds", "1", "--resume", "--fingerprint", "inputs-2")
    assert other.returncode == 64 and "the caller's fingerprint" in other.stderr
    (overlay / "schema.json").write_text('{"speedup": 1.9}')  # the overlay written again under the same path
    rewritten = run_sweep(tmp_path, port, *arms, "--rounds", "1", "--append", "--fingerprint", "inputs-1")
    assert rewritten.returncode == 64 and "measured directories hold" in rewritten.stderr


def test_a_server_that_failed_in_a_round_kept_from_before_still_fails_the_run_unless_the_round_is_run_again(
    tmp_path,
):
    port = free_port()
    arms = ("--arm", f"a:off,{SLOW}", "--arm", f"b:off,{SLOW}")
    assert run_sweep(tmp_path, port, *arms, "--rounds", "2").returncode == 0
    path = tmp_path / "raw.json"
    raw = json.loads(path.read_text())
    broken = raw["rounds"][0]["launches"][1]
    broken.update(ok=False, error="the server exited with -9")  # as a run of which one server had died
    broken.pop("values_tok_s")
    path.write_text(json.dumps(raw))
    resumed = run_sweep(tmp_path, port, *arms, "--rounds", "2", "--resume")
    assert resumed.returncode == 1  # nothing was left to run, and the file still holds a server that failed
    assert len(json.loads(path.read_text())["rounds"]) == 2
    again = run_sweep(
        tmp_path, port, *arms, "--rounds", "2", "--resume", "--rerun-failed-rounds", "the node was drained"
    )
    assert again.returncode == 0, again.stdout + again.stderr
    raw = json.loads(path.read_text())
    assert [r["round"] for r in raw["rounds"]] == [0, 1] and all(
        launch["ok"] for r in raw["rounds"] for launch in r["launches"]
    )
    assert raw["rounds_rerun"][0]["round"] == 0 and raw["rounds_rerun"][0]["reason"] == "the node was drained"
    assert raw["rounds_rerun"][0]["servers"][1]["error"] == "the server exited with -9"
    assert raw["rounds_rerun"][0]["whole"] is True and raw["segments"][0]["resumed_at_round"] == [0]


def test_a_server_that_failed_in_the_round_that_was_cut_short_is_not_dropped_with_it(tmp_path):
    """The first arm of a round failed, and the call was cut before the second arm ran. The round is not whole,
    and a resume that only keeps whole rounds would measure it again as if nothing had happened."""
    port = free_port()
    arms = ("--arm", f"a:off,{SLOW}", "--arm", f"b:off,{SLOW}", "--arm", f"c:off,{SLOW}")
    assert run_sweep(tmp_path, port, *arms, "--rounds", "2").returncode == 0
    path = tmp_path / "raw.json"
    whole = json.loads(path.read_text())

    def cut(failed_position: int) -> dict:
        raw = json.loads(json.dumps(whole))
        last = raw["rounds"][1]
        last["launches"] = last["launches"][
            : failed_position + 1
        ]  # the arms after the one that failed never ran
        last["launches"][failed_position].update(ok=False, error="the arm's server exited with -9")
        last["launches"][failed_position].pop("values_tok_s")
        return raw

    for failed_position in (0, 1):  # the first arm of the round; the second of three
        path.write_text(json.dumps(cut(failed_position)))
        resumed = run_sweep(tmp_path, port, *arms, "--rounds", "2", "--resume")
        assert (
            resumed.returncode == 1
            and "records 1 round(s) with a server that failed: not resumed" in resumed.stderr
        )
        assert json.loads(path.read_text()) == cut(failed_position)  # nothing was run, nothing was dropped
        again = run_sweep(
            tmp_path, port, *arms, "--rounds", "2", "--resume", "--rerun-failed-rounds", "preempted node"
        )
        assert again.returncode == 0, again.stdout + again.stderr
        raw = json.loads(path.read_text())
        assert [len(r["launches"]) for r in raw["rounds"]] == [3, 3] and all(
            s["ok"] for r in raw["rounds"] for s in r["launches"]
        )
        kept = raw["rounds_rerun"][-1]
        assert (kept["round"], kept["whole"], kept["reason"]) == (1, False, "preempted node")
        assert [s["ok"] for s in kept["servers"]] == [True] * failed_position + [False]
        assert kept["servers"][failed_position]["error"] == "the arm's server exited with -9"


def test_a_server_that_fails_is_recorded_and_its_round_is_not_a_pair(tmp_path):
    port = free_port()
    done = run_sweep(tmp_path, port, "--arm", f"a:off,{SLOW}", "--arm", f"b:off,{SLOW}+FAKE_FAIL=start",
                     "--compare", "aa:a:b", "--rounds", "1")  # fmt: skip
    assert done.returncode == 1
    raw = json.loads((tmp_path / "raw.json").read_text())
    by_arm = {launch["arm"]: launch for launch in raw["rounds"][0]["launches"]}
    assert by_arm["a"]["ok"] and not by_arm["b"]["ok"] and "exited with 3" in by_arm["b"]["error"]
    assert by_arm["b"]["evidence"]["failure_lines"] == 1
    diffs, dropped, used = sv.paired(raw, "a", "b", "decode_bs4")
    assert diffs == [] and used == [] and dropped[0]["arm"] == "b"


def test_a_port_that_already_answers_is_not_measured(tmp_path):
    """A server left on the port by a run that was killed: both arms would be timed on it."""
    import socket

    with socket.socket() as leftover:
        leftover.bind(("127.0.0.1", 0))
        leftover.listen(1)
        done = run_sweep(tmp_path, leftover.getsockname()[1], "--arm", f"a:off,{SLOW}", "--arm", f"b:off,{FAST}",
                         "--rounds", "1")  # fmt: skip
    assert done.returncode == 1
    launches = json.loads((tmp_path / "raw.json").read_text())["rounds"][0]["launches"]
    assert all(not launch["ok"] and "already answers" in launch["error"] for launch in launches)
    assert all("values_tok_s" not in launch for launch in launches)


def test_every_server_gets_a_free_port_and_must_be_the_one_that_was_started(tmp_path):
    """Port 0, the default: no fixed port to share with another job of the node. And a server that answers with
    another checkpoint than the launch's is not the launch's server."""
    done = run_sweep(tmp_path, 0, "--arm", f"a:off,{SLOW}", "--arm", f"b:off,{SLOW}+FAKE_MODEL_PATH=/another/job/model",
                     "--rounds", "1")  # fmt: skip
    assert done.returncode == 1
    by_arm = {
        launch["arm"]: launch
        for launch in json.loads((tmp_path / "raw.json").read_text())["rounds"][0]["launches"]
    }
    assert by_arm["a"]["ok"] and by_arm["a"]["values_tok_s"]
    assert not by_arm["b"]["ok"] and "not this launch's checkpoint" in by_arm["b"]["error"]
    ports = {Path(launch["log"]).read_text().split("--port ")[1].split()[0] for launch in by_arm.values()}
    assert "0" not in ports and all(int(port) > 1024 for port in ports)


def test_a_window_under_the_minimum_is_invalid_not_a_number(tmp_path):
    port = free_port()
    done = run_sweep(tmp_path, port, "--arm", f"a:off,{SLOW}", "--arm", f"b:off,{SLOW}", "--rounds", "1",
                     "--min-window-s", "0.3")  # fmt: skip
    assert done.returncode == 1, (
        done.stdout + done.stderr
    )  # a point that was not validly measured fails the run
    launch = json.loads((tmp_path / "raw.json").read_text())["rounds"][0]["launches"][0]
    assert (
        "decode_bs4" not in launch["values_tok_s"]
        and "under 0.3 s" in launch["invalid_points"]["decode_bs4"][0]
    )
    assert launch["values_tok_s"] == {} and set(launch["invalid_points"]) == {
        "decode_bs4",
        "decode_bs1",
        "prefill_s",
    }
    # and the file is not resumed as it is: the round is measured again when the caller says so
    port = free_port()
    args = ("--arm", f"a:off,{SLOW}", "--arm", f"b:off,{SLOW}", "--rounds", "1")
    assert run_sweep(tmp_path, port, *args, "--min-window-s", "0.3", "--resume").returncode == 1
    raw = json.loads((tmp_path / "raw.json").read_text())
    assert len(raw["rounds"]) == 1 and raw.get("rounds_rerun", []) == []


# --- a server's value from its passes -----------------------------------------------------------------------


def decode_pass(w1: float, w2: float, bs: int = 16) -> dict:
    return {"kind": "decode", "batch_size": bs, "wall_n1_s": w1, "wall_n2_s": w2, "window_s": w2 - w1,
            "tok_s": bs * 640 / (w2 - w1), "valid": True, "problems": []}  # fmt: skip


def test_a_stall_in_one_pass_does_not_move_a_servers_value():
    """Job data: bs=16, two passes, the second one's long batch stalled for four seconds (1126 tok/s for 2010)."""
    clean, stalled = decode_pass(1.6176, 6.7120), decode_pass(1.6739, 10.7677)
    by_min_wall = sv.point_value([clean, stalled], {**PROTOCOL, "estimator": "min_wall"})
    assert by_min_wall == pytest.approx(16 * 640 / (6.7120 - 1.6176))
    assert sv.point_value([clean, stalled], PROTOCOL) == pytest.approx(
        (2010.05 + 1126.04) / 2, abs=0.1
    )  # the median of two
    # a stall in the short batch would make the window shorter and the server look faster: not with min_wall
    early = decode_pass(3.4591, 9.5706, bs=32)
    assert early["tok_s"] > 3300
    assert sv.point_value(
        [decode_pass(2.6038, 9.3026, bs=32), early], {**PROTOCOL, "estimator": "min_wall"}
    ) == (pytest.approx(32 * 640 / (9.3026 - 2.6038)))
    prefill = [{"kind": "prefill", "prompt_tokens": 262144, "window_s": w, "tok_s": 262144 / w, "problems": []}
               for w in (2.75, 3.9)]  # fmt: skip
    assert sv.point_value(prefill, {**PROTOCOL, "estimator": "min_wall"}) == pytest.approx(262144 / 2.75)


def test_a_raw_file_is_summarised_again_from_its_passes_under_another_protocol_id():
    protocol = {**PROTOCOL, "decode_bs": [16], "prefill": []}
    launches = [
        {"arm": arm, "position": i, "ok": True, "invalid_points": {}, "values_tok_s": {"decode_bs16": 0.0},
         "passes": [{"decode_bs16": decode_pass(1.6, 6.7)}, {"decode_bs16": decode_pass(1.6, 6.7 + stall)}]}
        for i, (arm, stall) in enumerate((("off_a", 0.0), ("off_b", 4.0)))
    ]  # fmt: skip
    raw = {"protocol": protocol, "corpus_sha256": "c" * 64, "protocol_id": sv.protocol_id(protocol, "c" * 64),
           "rounds": [{"round": 0, "order": ["off_a", "off_b"], "launches": launches}]}  # fmt: skip
    again = sv.reestimate(raw, "min_wall")
    a, b = (launch["values_tok_s"]["decode_bs16"] for launch in again["rounds"][0]["launches"])
    assert a == b == pytest.approx(16 * 640 / 5.1, abs=0.01)
    assert again["protocol"]["estimator"] == "min_wall" and again["protocol_id"] != raw["protocol_id"]
    assert again["reestimated_from"] == {"protocol_id": raw["protocol_id"], "estimator": "median"}
    assert raw["rounds"][0]["launches"][0]["values_tok_s"] == {
        "decode_bs16": 0.0
    }  # the file given is not changed
