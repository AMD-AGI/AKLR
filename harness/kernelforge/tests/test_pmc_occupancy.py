# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for occupancy-aware PMC diagnosis.

The wait/MFMA ratio alone diagnoses only memory vs compute. For skinny-M decode GEMMs the
binding constraint is occupancy (too few workgroups for the CUs), so the diagnosis derives
workgroups from the dispatch geometry and reports OCCUPANCY-BOUND first when the launch is
starved.
"""

from __future__ import annotations

from kernel_agents.mcp_server.parsers.rocprofv3 import (
    CU_COUNTS,
    OCCUPANCY_FLOOR,
    KernelPMC,
    parse_rocprofv3_csv,
)


def _k(grid, wg, **counters):
    return KernelPMC(kernel_name="_w8a8", counters=counters, grid_size=grid, workgroup_size=wg)


def test_workgroups_and_occupancy_derived_from_geometry():
    # 17 workgroups (the DSR1 baseline) on 256 CUs = 6.6% occupancy.
    k = _k(17 * 256, 256)   # grid = 17 wg * 256 threads/wg
    assert k.workgroups == 17
    assert round(k.occupancy_frac(256) * 100, 1) == 6.6


def test_launch_starved_is_occupancy_bound_even_if_memory_wait_high():
    # High wait/MFMA (would say MEMORY-BOUND) but only 17/256 CUs -> occupancy wins.
    k = _k(17 * 64, 64, SQ_WAIT_INST_ANY=100000, SQ_INSTS_VALU_MFMA_BF16=100)
    assert k.wait_mfma_ratio > 10          # memory-bound by the old rule
    assert "OCCUPANCY-BOUND" in k.diagnosis
    assert "17 workgroups on 256 CUs" in k.diagnosis
    assert "split-K" in k.diagnosis


def test_full_occupancy_falls_through_to_memory_compute():
    # 300 workgroups on 256 CUs = fully subscribed -> occupancy is not the lever.
    k = _k(300 * 64, 64, SQ_WAIT_INST_ANY=100000, SQ_INSTS_VALU_MFMA_BF16=100)
    assert k.occupancy_frac(256) > OCCUPANCY_FLOOR
    assert "OCCUPANCY-BOUND" not in k.diagnosis
    assert "MEMORY-BOUND" in k.diagnosis


def test_full_occupancy_compute_bound_preserved():
    k = _k(512 * 64, 64, SQ_WAIT_INST_ANY=100, SQ_INSTS_VALU_MFMA_BF16=100000)
    assert "COMPUTE-BOUND" in k.diagnosis   # low wait ratio + full occupancy


def test_mfma_count_excludes_busy_cycles_and_mops_units():
    k = _k(
        256 * 256,
        256,
        SQ_WAIT_INST_ANY=42_000,
        SQ_INSTS_VALU_MFMA_F8=2_000,
        SQ_INSTS_VALU_MFMA_BF16=0,
        SQ_INSTS_VALU_MFMA_MOPS_F8=222_000,
        SQ_VALU_MFMA_BUSY_CYCLES=58_000,
    )
    assert k.mfma_count == 2_000
    assert k.wait_mfma_ratio == 21.0
    assert "MEMORY-BOUND" in k.diagnosis


def test_no_geometry_preserves_old_wait_based_diagnosis():
    # Missing dispatch dims -> occupancy unknown -> old behavior (memory/compute) unchanged.
    k = KernelPMC(kernel_name="_w8a8", counters={"SQ_WAIT_INST_ANY": 100000,
                                                 "SQ_INSTS_VALU_MFMA_BF16": 100})
    assert k.workgroups is None and k.occupancy_frac() is None
    assert "MEMORY-BOUND" in k.diagnosis


def test_cu_count_table():
    assert CU_COUNTS["gfx950"] == 256 and CU_COUNTS["gfx942"] == 304


def test_csv_parse_captures_grid_geometry(tmp_path):
    csv = tmp_path / "pmc.csv"
    csv.write_text(
        "KernelName,Grid_Size,Workgroup_Size,SQ_WAIT_INST_ANY,SQ_INSTS_VALU_MFMA_BF16\n"
        "_w8a8_block_fp8_matmul,4352,256,100000,100\n"
    )
    ks = parse_rocprofv3_csv(csv)
    assert len(ks) == 1
    k = ks[0]
    assert k.grid_size == 4352 and k.workgroup_size == 256
    assert k.workgroups == 17                       # 4352 / 256
    # geometry columns must NOT leak into the counters (would corrupt wait/MFMA)
    assert "Grid_Size" not in k.counters and "Workgroup_Size" not in k.counters
    assert "OCCUPANCY-BOUND" in k.diagnosis


def test_csv_parse_pivots_rocm_72_long_form_counter_rows(tmp_path):
    csv = tmp_path / "counter_collection.csv"
    csv.write_text(
        '"Dispatch_Id","Grid_Size","Kernel_Name","Workgroup_Size",'
        '"Counter_Name","Counter_Value","Start_Timestamp","End_Timestamp"\n'
        '7,65536,"_mla_gluon",256,"SQ_INSTS_VALU",1326080,1000,1450\n'
        '7,65536,"_mla_gluon",256,"SQ_INSTS_VALU_MFMA_F8",61440,1000,1450\n'
    )
    kernels = parse_rocprofv3_csv(csv)
    assert len(kernels) == 1
    kernel = kernels[0]
    assert kernel.dispatch_id == 7
    assert kernel.duration_ns == 450
    assert kernel.workgroups == 256
    assert kernel.counters == {
        "SQ_INSTS_VALU": 1326080,
        "SQ_INSTS_VALU_MFMA_F8": 61440,
    }


def test_csv_parse_preserves_fractional_metrics_and_resources(tmp_path):
    csv = tmp_path / "counter_collection.csv"
    csv.write_text(
        '"Dispatch_Id","Grid_Size","Kernel_Name","Workgroup_Size",'
        '"LDS_Block_Size","Scratch_Size","VGPR_Count","Accum_VGPR_Count",'
        '"SGPR_Count","Counter_Name","Counter_Value","Start_Timestamp",'
        '"End_Timestamp"\n'
        '10,147456,"logits_hist",512,16384,0,40,0,48,'
        '"MeanOccupancyPerCU",3.188207,1000,11000\n'
        '10,147456,"logits_hist",512,16384,0,40,0,48,'
        '"SIMD_UTILIZATION",0.354433833,1000,11000\n'
    )
    kernel = parse_rocprofv3_csv(csv)[0]
    assert kernel.counters["MeanOccupancyPerCU"] == 3.188207
    assert kernel.counters["SIMD_UTILIZATION"] == 0.354433833
    assert kernel.lds_block_size == 16384
    assert kernel.scratch_size == 0
    assert kernel.vgpr_count == 40
    assert kernel.accum_vgpr_count == 0
    assert kernel.sgpr_count == 48


def test_non_mfma_kernel_is_not_automatically_memory_bound():
    kernel = _k(
        384 * 256,
        256,
        SQ_WAIT_INST_ANY=180_000,
        TCC_HIT_sum=30_000,
        TCC_MISS_sum=10_000,
        SIMD_UTILIZATION=0.30,
    )
    assert kernel.wait_mfma_ratio == float("inf")
    assert "LATENCY/CONTROL-BOUND" in kernel.diagnosis
    assert "MEMORY-BOUND" not in kernel.diagnosis


def test_runtime_occupancy_and_lds_conflicts_refine_diagnosis():
    launch_limited = _k(
        198 * 64,
        64,
        MeanOccupancyPerCU=0.16,
        SIMD_UTILIZATION=0.04,
    )
    assert "OCCUPANCY-BOUND" in launch_limited.diagnosis

    lds_limited = _k(
        288 * 512,
        512,
        SQ_INSTS_VALU_MFMA_F8=24_576,
        SQ_WAIT_INST_ANY=700_000,
        SQ_LDS_BANK_CONFLICT=70_000,
        SQ_LDS_IDX_ACTIVE=175_000,
    )
    assert "LDS-BOUND" in lds_limited.diagnosis


def test_csv_parse_does_not_treat_agent_info_as_kernel_dispatch(tmp_path):
    csv = tmp_path / "agent_info.csv"
    csv.write_text("Name,Cu_Count,Wave_Front_Size\nAgent 2,256,64\n")
    assert parse_rocprofv3_csv(csv) == []
