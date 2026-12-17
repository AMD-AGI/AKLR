# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for output parsers."""

from kernel_agents.mcp_server.parsers.compiler_output import (
    parse_compiler_errors,
    parse_register_info,
)
from kernel_agents.mcp_server.parsers.rocprofv3 import KernelPMC


def test_parse_register_info():
    isa_output = """
    .vgpr_count: 240
    .agpr_count: 128
    .sgpr_count: 102
    .lds_size: 65536
    ScratchSize: 0
    """
    info = parse_register_info(isa_output)
    assert info.vgpr == 240
    assert info.agpr == 128
    assert info.sgpr == 102
    assert info.lds_bytes == 65536
    assert info.spill_bytes == 0
    assert not info.has_spill
    assert "occupancy≥2" in info.occupancy_analysis


def test_parse_register_info_high_pressure():
    isa_output = """
    .vgpr_count: 296
    .agpr_count: 0
    .sgpr_count: 108
    ScratchSize: 128
    """
    info = parse_register_info(isa_output)
    assert info.vgpr == 296
    assert info.has_spill
    assert "occupancy=1" in info.occupancy_analysis


def test_parse_compiler_errors():
    output = """
    file.cpp:42: error: no matching function for call to 'foo'
    file.cpp:43: warning: unused variable 'x'
    file.cpp:50: error: expected ';'
    """
    errors = parse_compiler_errors(output)
    assert len(errors) == 2
    assert "no matching function" in errors[0]


def test_kernel_pmc_diagnosis():
    # Compute-bound kernel
    k = KernelPMC(
        kernel_name="test_kernel",
        counters={
            "SQ_INSTS_VALU_MFMA_BF16": 10000,
            "SQ_WAIT_INST_ANY": 30000,
        },
    )
    assert k.wait_mfma_ratio == 3.0
    assert "COMPUTE-BOUND" in k.diagnosis

    # Memory-bound kernel
    k2 = KernelPMC(
        kernel_name="test_kernel2",
        counters={
            "SQ_INSTS_VALU_MFMA_BF16": 1000,
            "SQ_WAIT_INST_ANY": 50000,
        },
    )
    assert k2.wait_mfma_ratio == 50.0
    assert "MEMORY-BOUND" in k2.diagnosis


def test_kernel_pmc_normalizes_mfma_and_lds_cycle_domains():
    k = KernelPMC(
        kernel_name="test_kernel",
        counters={
            "SQ_VALU_MFMA_BUSY_CYCLES": 200,
            "SQ_BUSY_CU_CYCLES": 250,
            "SQ_LDS_BANK_CONFLICT": 40,
            "SQ_LDS_IDX_ACTIVE": 160,
        },
    )
    assert k.mfma_busy_pct == 20.0
    assert k.lds_bank_conflict_pct == 25.0
