# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Scope and evidence guards for automatic kernel roofline assessment."""

from __future__ import annotations

import pytest

from kernel_agents.pipeline.kernel_roofline import (
    analyze_kernel_task,
    compact_summary,
    gap_directive,
)


def test_complete_stage_ledger_builds_scope_matched_engineering_roofline():
    task = {
        "operation": "two_stage_kernel",
        "dtype": "fp8",
        "shapes": {"primary": {"M": 6}},
        "roofline_model": {
            "complete": True,
            "timing_domain": "graph",
            "graph_pedestal_us": 10.0,
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 2.0,
                "cache_tbs": 4.0,
                "cu_count": 256,
                "source": "workload_probe",
            },
            "stages": [
                {"name": "producer", "flops": 100e6, "hbm_bytes": 4e6},
                {"name": "reducer", "flops": 50e6, "latency_floor_us": 3.0},
            ],
        },
        "roofline": {"measured_us": 18.0, "target_fraction": 0.85},
    }

    result = analyze_kernel_task(task)

    assert result["engineering_bound_us"] == 15.0
    assert result["efficiency"] == round(15.0 / 18.0, 6)
    assert result["target_latency_us"] == round(15.0 / 0.85, 6)
    assert result["evidence_level"] == "stage_ledger"


def test_stage_measurements_produce_actionable_gap_distribution():
    task = {
        "operation": "two_stage_kernel",
        "roofline_model": {
            "complete": True,
            "timing_domain": "raw_kernel",
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 2.0,
                "source": "workload_probe",
            },
            "stages": [
                {
                    "name": "producer",
                    "latency_floor_us": 4.0,
                    "measured_us": 4.4,
                    "evidence": "stage_ab.json",
                },
                {"name": "reducer", "latency_floor_us": 2.0, "measured_us": 2.5},
                {
                    "name": "handoff",
                    "removable_overhead": True,
                    "measured_us": 1.0,
                },
            ],
        },
        "roofline": {"measured_us": 7.9, "target_fraction": 0.85},
    }

    result = analyze_kernel_task(task)

    assert result["engineering_bound_us"] == 6.0
    assert result["gap_us"] == 1.9
    assert result["gap_distribution"] == [
        {"name": "producer", "gap_us": 0.4, "share": 0.210526, "evidence": "stage_ab.json"},
        {"name": "reducer", "gap_us": 0.5, "share": 0.263158, "evidence": None},
        {"name": "handoff", "gap_us": 1.0, "share": 0.526316, "evidence": None},
    ]


def test_profiled_critical_path_shares_replace_isolated_stage_attribution():
    task = {
        "operation": "two_stage_kernel",
        "roofline_model": {
            "complete": True,
            "timing_domain": "raw_kernel",
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 2.0,
                "source": "workload_probe",
            },
            "stages": [
                {
                    "name": "producer",
                    "latency_floor_us": 4.0,
                    "measured_us": 4.4,
                    "measurement_context": "isolated_graph",
                    "critical_path_share": 0.64,
                },
                {
                    "name": "reducer",
                    "latency_floor_us": 2.0,
                    "measured_us": 2.5,
                    "measurement_context": "isolated_graph",
                    "critical_path_share": 0.36,
                },
            ],
        },
        "roofline": {"measured_us": 7.8},
    }

    result = analyze_kernel_task(task)

    producer, reducer = result["stages"]
    assert producer["isolated_measured_us"] == 4.4
    assert producer["measured_us"] == 4.992
    assert producer["gap_us"] == 0.992
    assert reducer["isolated_measured_us"] == 2.5
    assert reducer["measured_us"] == 2.808
    assert reducer["gap_us"] == 0.808
    assert [item["name"] for item in result["gap_distribution"]] == [
        "producer",
        "reducer",
    ]
    assert "largest measured gap=producer" in gap_directive(result)


def test_isolated_stage_gaps_are_not_subtracted_without_path_shares():
    task = {
        "operation": "two_stage_kernel",
        "roofline_model": {
            "complete": True,
            "timing_domain": "raw_kernel",
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 2.0,
                "source": "workload_probe",
            },
            "stages": [
                {
                    "name": "producer",
                    "latency_floor_us": 4.0,
                    "measured_us": 4.4,
                    "measurement_context": "isolated_graph",
                },
                {
                    "name": "reducer",
                    "latency_floor_us": 2.0,
                    "measured_us": 2.5,
                    "measurement_context": "isolated_graph",
                },
            ],
        },
        "roofline": {"measured_us": 7.8},
    }

    result = analyze_kernel_task(task)

    assert result["gap_distribution"] == [
        {
            "name": "unattributed_residual",
            "gap_us": 1.8,
            "share": 1.0,
            "evidence": "whole measurement minus bounded stage gaps",
        }
    ]
    assert result["stages"][0]["isolated_gap_us"] == 0.4
    assert "Isolated-stage timings are excluded" in " ".join(result["warnings"])


def test_uncalibrated_explicit_bound_is_steering_only():
    task = {
        "operation": "kernel",
        "roofline": {
            "engineering_bound_us": 5.7,
            "measured_us": 7.8,
            "timing_domain": "raw_kernel",
        },
    }

    result = analyze_kernel_task(task)

    assert result["engineering_bound_us"] == 5.7
    assert result["efficiency"] == round(5.7 / 7.8, 6)
    assert not result["acceptance_ready"]
    assert result["evidence_level"] == "unverified_contract"
    assert "reproducible calibration" in " ".join(result["missing_evidence"])


def test_calibrated_bound_cannot_override_conflicting_complete_stage_ledger():
    task = {
        "operation": "kernel",
        "roofline_model": {
            "complete": True,
            "timing_domain": "raw_kernel",
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 2.0,
                "source": "workload_probe",
            },
            "stages": [{"name": "kernel", "latency_floor_us": 6.0}],
        },
        "roofline": {
            "engineering_bound_us": 5.0,
            "measured_us": 8.0,
            "timing_domain": "raw_kernel",
            "calibration": {"equation": "legacy", "evidence": ["legacy.json"]},
        },
    }

    result = analyze_kernel_task(task)

    assert not result["acceptance_ready"]
    assert "agreement between explicit bound" in " ".join(result["missing_evidence"])


def test_overlap_group_uses_max_while_groups_are_sequential():
    task = {
        "operation": "overlapped",
        "roofline_model": {
            "complete": True,
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 1.0,
                "source": "measured",
            },
            "stages": [
                {"name": "load", "overlap_group": "main", "hbm_bytes": 4e6},
                {"name": "math", "overlap_group": "main", "flops": 200e6},
                {"name": "reduce", "latency_floor_us": 3.0},
            ],
        },
        "roofline": {"measured_us": 8.0},
    }

    result = analyze_kernel_task(task)

    assert result["engineering_bound_us"] == 7.0  # max(load=4, math=2) + reduce=3


def test_graph_stage_ledger_without_pedestal_stays_diagnostic():
    task = {
        "operation": "graph_kernel",
        "roofline_model": {
            "complete": True,
            "timing_domain": "graph",
            "hardware": {
                "compute_tflops": 100.0,
                "hbm_tbs": 1.0,
                "source": "measured",
            },
            "stages": [{"name": "kernel", "flops": 100e6}],
        },
        "roofline": {"measured_us": 8.0},
    }

    result = analyze_kernel_task(task)

    assert result["engineering_bound_us"] is None
    assert any("pedestal" in warning for warning in result["warnings"])


def test_stage_ledger_with_generic_peaks_cannot_be_an_engineering_roofline():
    task = {
        "operation": "kernel",
        "roofline_model": {
            "complete": True,
            "timing_domain": "raw_kernel",
            "stages": [{"name": "kernel", "flops": 100e6}],
        },
        "roofline": {"measured_us": 8.0},
    }

    result = analyze_kernel_task(task)

    assert result["engineering_bound_us"] is None
    assert "workload-matched effective hardware ceilings" in result["missing_evidence"]


def test_sparse_mla_inference_is_diagnostic_and_reports_underfill():
    task = {
        "operation": "sparse_mla_decode_attention",
        "dtype": "fp8",
        "gpu_target": "gfx950",
        "shapes": {
            "primary": {
                "seq": 6,
                "heads": 16,
                "qk_head_dim": 576,
                "v_head_dim": 512,
                "topk": 2048,
            }
        },
    }

    result = analyze_kernel_task(task)

    stage = result["stages"][0]
    assert stage["flops"] == 427_819_008
    assert stage["requested_bytes"] == 13_627_392
    assert stage["workgroups"] == 192
    assert stage["cu_coverage"] == 0.75
    assert "hbm_us" not in stage["terms_us"]
    assert result["engineering_bound_us"] is None
    assert any("requested traffic" in warning for warning in result["warnings"])


def test_legacy_contract_text_is_parsed_without_mixing_graph_benchmark():
    task = {
        "operation": "sparse_mla_decode_attention",
        "backends": ["flydsl"],
        "shapes": {"primary": {"seq": 6}},
        "roofline_gap_contract": {
            "target": "seq6 raw remains 9.38 us against the 5.70-us engineering bound."
        },
    }
    output = """=== seq6/real
  PASS: tilelang=24.52us flydsl=17.24us speedup=1.42x
median_ms: 0.034700
"""

    result = analyze_kernel_task(task, benchmark_output=output)

    assert result["timing_domain"] == "raw_kernel"
    assert result["measurement"]["us"] == 9.38
    assert result["engineering_bound_us"] == 5.7
    assert result["observed_benchmark"]["us"] == 17.24
    assert any("timing domains" in warning for warning in result["warnings"])
    assert "60.8%" in compact_summary(result)


def test_gemm_shape_is_inferred_but_maf_defaults_are_disclosed():
    task = {
        "operation": "gemm",
        "dtype": "fp8",
        "shapes": {"primary": {"M": 8, "N": 6144, "K": 6144}},
    }

    result = analyze_kernel_task(task, benchmark_output="median_us: 17.9")

    assert result["stages"][0]["governing_term"] == "hbm_us"
    assert result["diagnostic_floor_us"] > 0
    assert result["engineering_bound_us"] is None
    assert "workload-matched effective hardware ceilings" in result["missing_evidence"]


def test_complete_flag_cannot_promote_an_inferred_diagnostic_to_engineering_roofline():
    task = {
        "operation": "sparse_mla_decode_attention",
        "shapes": {
            "primary": {
                "seq": 6,
                "heads": 16,
                "qk_head_dim": 576,
                "v_head_dim": 512,
                "topk": 2048,
            }
        },
        "roofline_model": {"complete": True},
        "roofline": {"measured_us": 9.0},
    }

    result = analyze_kernel_task(task)

    assert result["evidence_level"] == "diagnostic_only"
    assert result["engineering_bound_us"] is None


def test_host_measurement_overrides_stale_contract_in_loop_mode():
    task = {
        "operation": "gemm",
        "shapes": {"primary": {"M": 8, "N": 16, "K": 32}},
        "roofline": {"engineering_bound_us": 5.0, "measured_us": 99.0},
    }

    result = analyze_kernel_task(task, measured_us=7.0)

    assert result["measurement"] == {"us": 7.0, "source": "host_wallclock"}
    assert result["efficiency"] == round(5.0 / 7.0, 6)
    assert "edit must reduce a measured critical-path term" in gap_directive(result)


def test_prefill_aliases_and_existing_narrative_contract_are_understood():
    task = {
        "operation": "sparse_mla_prefill_attention",
        "dtype": "fp8",
        "shapes": {
            "primary": {
                "tokens": 32768,
                "heads": 16,
                "q_nope_dim": 512,
                "q_rope_dim": 64,
                "v_head_dim": 512,
                "topk": 2048,
            }
        },
        "roofline_gap_contract": {
            "target": (
                "T32768 <=2823.53 us (85% of 2400-us engineering bound); "
                "accepted r44 is 2877.27 us / 83.41%."
            )
        },
    }

    result = analyze_kernel_task(task)

    assert result["engineering_bound_us"] == 2400.0
    assert result["measurement"]["us"] == 2877.27
    assert result["target_fraction"] == 0.85
    assert result["stages"][0]["flops"] == 2_336_462_209_024
    assert result["status"] == "needs_evidence"
    assert "acceptance blocked" in compact_summary(result)


def test_target_fraction_accepts_human_percent_but_rejects_invalid_percent():
    task = {
        "operation": "unknown_kernel",
        "roofline": {
            "engineering_bound_us": 10.0,
            "measured_us": 12.0,
            "target_fraction": 85,
        },
    }

    assert analyze_kernel_task(task)["target_fraction"] == 0.85
    task["roofline"]["target_fraction"] = "85%"
    assert analyze_kernel_task(task)["target_fraction"] == 0.85
    task["roofline"]["target_fraction"] = 101
    with pytest.raises(ValueError, match="target_fraction"):
        analyze_kernel_task(task)
    task["roofline"]["target_fraction"] = 0
    with pytest.raises(ValueError, match="target_fraction"):
        analyze_kernel_task(task)
