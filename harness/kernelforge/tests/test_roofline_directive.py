# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the roofline steering directive.

roofline_directive() turns analyze_gemm() into a quantified, single-kernel steering hint
injected into the agent's prompt each iteration — and, for skinny-M decode GEMMs, steers to
CONCURRENCY (more workgroups) rather than load-vectorization, because occupancy is what they
hit first.
"""

from __future__ import annotations

from kernel_agents.pipeline.roofline import ROOFLINE_FRAC, analyze_gemm, roofline_directive


def test_skinny_m_memory_bound_steers_to_concurrency():
    # The DSR1 decode shape at a mid-optimization latency: memory-bound, far from floor.
    a = analyze_gemm(32, 2112, 7168, 20.0)  # 20 us — well above the ~2 us floor
    d = roofline_directive(a)
    assert a["bound"] == "memory" and a["roofline_frac"] < ROOFLINE_FRAC
    assert "MEMORY-BOUND" in d
    assert "EXPOSE CONCURRENCY" in d          # the occupancy lever, not vectorization
    assert "split-K" in d and "N-tiling" in d
    assert "256" in d                         # names the actual gfx950 CU count, not a guess
    assert "%" in d                           # quantified
    assert "above the MAF floor" in d         # gap surfaced


def test_large_m_memory_bound_does_not_push_concurrency():
    # Large M is not launch-starved -> the generic HBM-traffic advice, not concurrency.
    d = roofline_directive({"bound": "memory", "roofline_frac": 0.3, "M": 4096,
                            "achieved_bw_tbs": 1.9})
    assert "MEMORY-BOUND" in d and "30% of achievable HBM" in d
    assert "EXPOSE CONCURRENCY" not in d
    assert "vectorize" in d and "num_stages" in d


def test_memory_bound_near_roofline_says_fewer_bytes():
    d = roofline_directive({"bound": "memory", "roofline_frac": 0.72, "M": 32})
    assert "Near the HBM roofline" in d and "FEWER BYTES" in d
    assert "EXPOSE CONCURRENCY" not in d      # no headroom for concurrency


def test_compute_bound_below_roofline_says_mfma():
    d = roofline_directive({"bound": "compute", "roofline_frac": 0.4, "M": 512,
                            "achieved_tflops": 300.0})
    assert "COMPUTE-BOUND" in d and "40% of the MAF FLOP" in d
    assert "MFMA" in d and "num_warps" in d


def test_compute_bound_near_roofline_limited_headroom():
    d = roofline_directive({"bound": "compute", "roofline_frac": 0.9, "M": 512})
    assert "Near the FLOP roofline" in d


def test_gap_is_quantified():
    # frac 0.25 -> ~4.0x above the floor.
    d = roofline_directive({"bound": "memory", "roofline_frac": 0.25, "M": 32})
    assert "4.0x above the MAF floor" in d


def test_missing_fields_returns_empty():
    assert roofline_directive({}) == ""
    assert roofline_directive({"bound": "memory"}) == ""          # no frac
    assert roofline_directive({"roofline_frac": 0.3}) == ""       # no bound
    assert roofline_directive({"bound": "memory", "roofline_frac": 0.0, "M": 32}) == ""
