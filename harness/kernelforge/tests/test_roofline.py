# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the roofline analyzer (pure)."""
from __future__ import annotations

from kernel_agents.pipeline.roofline import GFX950, analyze_gemm, analyze_tuned_gemm_rows


def test_decode_small_m_is_memory_bound_and_recommends_fusion():
    # GLM-5.2 dense fp8 GEMM at decode M=8: weight-dominated, low AI → memory-bound,
    # ~26% of HBM roofline (our measured 17.9us) → FUSE.
    r = analyze_gemm(8, 6144, 6144, 17.9)
    assert r["bound"] == "memory"
    assert r["roofline_frac"] < 0.6
    assert r["recommendation"].startswith("FUSE")
    # sanity on the physics: ideal mem time ≈ 37.7MB / (0.8*8TB/s) ≈ 5.9us < 17.9us
    assert 0.2 < r["roofline_frac"] < 0.5


def test_prefill_large_m_shifts_toward_compute():
    # M=256 pushes AI past the ridge → compute-bound classification.
    r = analyze_gemm(256, 6144, 6144, 26.7)
    assert r["bound"] == "compute"
    assert r["achieved_tflops"] > 500


def test_near_roofline_reports_limited_headroom():
    # A hypothetical kernel hitting ~85% of the HBM roofline at small M.
    # bytes = 6144*6144 + 8*6144 + 8*6144*2 ≈ 37.9 MB; 0.8*8TB/s → ~5.9us ideal.
    # Memory-bound AND at the BW roofline → the lever is fewer bytes (MXFP4), which
    # is now stated consistently with analyze_measured (was a vague "NEAR ROOFLINE").
    r = analyze_gemm(8, 6144, 6144, 7.0)
    assert r["bound"] == "memory"
    assert r["roofline_frac"] > 0.6
    assert "AT HBM ROOFLINE" in r["recommendation"] and "FEWER BYTES" in r["recommendation"]


def test_fp4_measured_against_fp4_peak_not_fp8():
    # MXFP4 (0.5 B/weight) must use the fp4 peak (~10 PFLOPS), not fp8 (~5). A
    # compute-bound fp4 kernel scored against the fp8 peak reads ~2× too high a
    # roofline_frac, hiding real tuning headroom.
    from kernel_agents.pipeline.roofline import analyze_gemm, analyze_measured
    r8 = analyze_gemm(256, 6144, 6144, 26.7, w_dtype_bytes=1.0)   # fp8
    r4 = analyze_gemm(256, 6144, 6144, 26.7, w_dtype_bytes=0.5)   # mxfp4, same time
    assert r4["bound"] == "compute" and r8["bound"] == "compute"
    # same achieved TFLOPS, but fp4's roofline_frac is ~half (peak is 2× higher)
    assert abs(r4["roofline_frac"] - r8["roofline_frac"] / 2.0) < 0.02
    # analyze_measured must route mxfp4 through the SAME fp4 peak: with identical
    # compute-bound inputs, mxfp4's roofline_frac is half of fp8's (peak is 2× higher).
    flops = 2 * 256 * 6144 * 6144
    m8 = analyze_measured(flops, 20e6, 26.7, dtype="fp8")     # compute-bound
    m4 = analyze_measured(flops, 20e6, 26.7, dtype="mxfp4")
    assert m8["bound"] == "compute" and m4["bound"] == "compute"
    assert abs(m4["roofline_frac"] - m8["roofline_frac"] / 2.0) < 0.02


def test_rows_sorted_worst_first():
    rows = [{"M": 8, "N": 6144, "K": 6144, "us": 7.0},    # near roofline
            {"M": 8, "N": 6144, "K": 6144, "us": 17.9}]   # far → should sort first
    out = analyze_tuned_gemm_rows(rows)
    assert out[0]["us"] == 17.9 and out[-1]["us"] == 7.0


def test_arch_uses_maf_not_peak():
    # roofline_frac must be measured against MAF (0.5*peak flops, 0.8*peak bw),
    # so a kernel at exactly MAF bw reads ~1.0, not ~0.8.
    assert GFX950.maf_flops_frac == 0.5 and GFX950.maf_bw_frac == 0.8


def test_analyze_measured_at_roofline_recommends_fewer_bytes():
    from kernel_agents.pipeline.roofline import analyze_measured
    # MoE gemm1: ~363 MB measured HBM, 15 TFLOPS-worth of flops, 55us → ~6.6 TB/s.
    flops = 8 * 8 * 2 * 6144 * (2 * 512)
    r = analyze_measured(flops, 363e6, 55.0, dtype="fp8")
    assert r["bound"] == "memory"
    assert r["roofline_frac"] > 0.9           # at/above the 0.8*peak MAF
    assert "FEWER BYTES" in r["recommendation"]


def test_analyze_measured_below_roofline_recommends_fuse():
    from kernel_agents.pipeline.roofline import analyze_measured
    flops = 8 * 8 * 2 * 6144 * (2 * 512)
    r = analyze_measured(flops, 363e6, 120.0, dtype="fp8")   # 2x slower → ~3 TB/s
    assert r["bound"] == "memory" and r["roofline_frac"] < 0.6
    assert r["recommendation"].startswith("FUSE")
