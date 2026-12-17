# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for deterministic architect roofline gap distribution."""

from __future__ import annotations

from kernel_agents.pipeline.roofline_gap import build_roofline_gap_distribution


def test_roofline_gap_distribution_quantifies_decode_contract():
    task = {
        "gpu_target": "gfx950",
        "shapes": {
            "primary": {"seq": 24, "heads": 16},
            "production": [{"seq": 1}, {"seq": 6}, {"seq": 24}],
        },
        "roofline_gap_contract": {
            "current_best": "Worst production seq<=24 is about 24 us.",
            "traffic_gap": "Current requested traffic is about 13.60 MB versus ideal fused compulsory about 3.03 MB.",
            "partial_handoff": "Logical BF16 partial + FP32 LSE handoff is about 3.16 MB; requested read+write is about 6.32 MB.",
            "useful_compute_floor": "Useful compute is only about 0.185 us at MAF compute cap.",
        },
    }

    memo = build_roofline_gap_distribution(task, gpu_target="gfx950")

    assert "Architect roofline gap distribution" in memo
    assert "P0 HBM/requested traffic: ~78% removable bytes" in memo
    assert "P1 partial/reducer handoff: ~46% of requested bytes" in memo
    assert "P2 useful compute/MFMA: ~1% of current wall" in memo
    assert "sweep seq/M=1,6,24" in memo


def test_roofline_gap_distribution_handles_missing_measurements():
    memo = build_roofline_gap_distribution({"task_id": "x"}, gpu_target="gfx950")

    assert "P0 roofline gap: unknown" in memo
    assert "flops + HBM FETCH_SIZE/WRITE_SIZE" in memo


def test_roofline_gap_distribution_prioritizes_measured_stage_gaps():
    task = {
        "gpu_target": "gfx950",
        "shapes": {"primary": {"seq": 6}},
        "roofline_model": {
            "complete": True,
            "timing_domain": "raw_kernel",
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 2.0,
                "source": "workload_probe",
            },
            "stages": [
                {"name": "producer", "latency_floor_us": 4.0, "measured_us": 4.4},
                {"name": "handoff", "removable_overhead": True, "measured_us": 1.0},
            ],
        },
        "roofline": {"measured_us": 5.4},
    }

    memo = build_roofline_gap_distribution(task, gpu_target="gfx950")

    assert "P1 producer: 0.400 us, 29% of gap" in memo
    assert "P2 handoff: 1.000 us, 71% of gap" in memo


def test_roofline_distribution_exposes_acceptance_gap_and_respects_deprioritization():
    task = {
        "gpu_target": "gfx950",
        "roofline": {
            "engineering_bound_us": 7.164242,
            "measured_us": 8.612680,
            "target_fraction": 0.85,
            "timing_domain": "raw_kernel",
            "calibration": {
                "equation": "max(serial, traffic, dispatch)",
                "evidence": ["metrics/decode_roofline.json"],
            },
        },
        "roofline_gap_contract": {
            "partial_handoff": "The reducer is unchanged and is not the P0 term."
        },
    }

    memo = build_roofline_gap_distribution(task, gpu_target="gfx950")

    assert "acceptance gap 0.184 us to 85%" in memo
    assert "target=8.429 us" in memo
    assert "P2 partial/reducer handoff: measured non-primary" in memo
    assert "high-priority traffic" not in memo
