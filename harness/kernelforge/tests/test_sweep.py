# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the joint-sweep planner (pure core of the parallel-fan-out accelerator)."""

from __future__ import annotations

from kernel_agents.pipeline.sweep import (
    SweepSpec,
    best_result,
    matmul_workgroups,
    prune_by_occupancy,
    splitk_reduce_spec,
)


def test_generate_is_full_cartesian_product():
    spec = SweepSpec(axes={"SPLIT_K": [1, 2], "BLOCK_N": [16, 32]})
    cands = spec.generate()
    assert len(cands) == 4                                  # 2 x 2, joint not independent
    assert {"SPLIT_K": 1, "BLOCK_N": 16} in cands
    assert {"SPLIT_K": 2, "BLOCK_N": 32} in cands


def test_generate_empty_spec():
    assert SweepSpec().generate() == []


def test_matmul_workgroups_formula():
    # M=32, N=2112, BLOCK_M=32, BLOCK_N=128, SPLIT_K=1 -> 1 * 17 * 1 = 17 (the starved baseline)
    assert matmul_workgroups({"BLOCK_N": 128, "SPLIT_K": 1}, 32, 2112) == 17
    # BN=16 -> 132 N-tiles; SPLIT_K=5 -> 660 workgroups (the winning fan-out)
    assert matmul_workgroups({"BLOCK_N": 16, "SPLIT_K": 5}, 32, 2112) == 660
    # missing BLOCK_N -> can't estimate
    assert matmul_workgroups({"SPLIT_K": 4}, 32, 2112) is None


def test_prune_drops_launch_starved_keeps_the_rest():
    cands = [
        {"BLOCK_N": 128, "SPLIT_K": 1},   # 17 wg -> starved on 256 CUs
        {"BLOCK_N": 16, "SPLIT_K": 1},    # 132 wg -> ok (>= 128)
        {"BLOCK_N": 16, "SPLIT_K": 5},    # 660 wg -> ok
    ]
    kept, pruned = prune_by_occupancy(cands, 32, 2112, cu_count=256, min_occ=0.5)
    assert {"BLOCK_N": 128, "SPLIT_K": 1} in pruned         # provably starved, no bench
    assert len(kept) == 2 and len(pruned) == 1


def test_prune_is_fail_open_when_unestimable():
    # No BLOCK_N -> workgroups unknown -> keep (never prune blind).
    cands = [{"SPLIT_K": 3}]
    kept, pruned = prune_by_occupancy(cands, 32, 2112, cu_count=256)
    assert kept == cands and pruned == []


def test_best_result_picks_fastest_correct():
    results = [
        {"cfg": "a", "wall_ms": 0.011, "correct": True},
        {"cfg": "b", "wall_ms": 0.008, "correct": False},   # faster but WRONG -> ignored
        {"cfg": "c", "wall_ms": 0.009, "correct": True},
        {"cfg": "d", "wall_ms": None, "correct": True},      # unbenchable
    ]
    assert best_result(results)["cfg"] == "c"


def test_best_result_none_when_no_valid():
    assert best_result([{"wall_ms": 0.0, "correct": True},
                        {"wall_ms": 0.01, "correct": False}]) is None
    assert best_result([]) is None


def test_splitk_reduce_spec_is_the_coupled_grid():
    spec = splitk_reduce_spec()
    cands = spec.generate()
    assert len(cands) == 7 * 3 * 3                          # SPLIT_K x REDUCE_BLOCK x BLOCK_N
    assert all({"SPLIT_K", "REDUCE_BLOCK", "BLOCK_N"} == set(c) for c in cands)
