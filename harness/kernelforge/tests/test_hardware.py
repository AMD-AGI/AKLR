# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for CU-count resolution: real probe first, knowledge base second (not hardcoded)."""

from __future__ import annotations

from kernel_agents.pipeline.hardware import (
    CU_COUNTS,
    DEFAULT_CU_COUNT,
    cu_count_from_kb,
    parse_rocminfo_cu_count,
    resolve_cu_count,
)

# A trimmed, representative two-agent rocminfo dump (CPU agent + gfx950 GPU agent).
ROCMINFO = """
*******
Agent 1
*******
  Name:                    AMD EPYC 9004
  Device Type:             CPU
  Compute Unit:            96
*******
Agent 2
*******
  Name:                    gfx950
  Marketing Name:          AMD Instinct MI355X
  Device Type:             GPU
  Compute Unit:            256
  Wavefront Size:          64
"""


def test_probe_reads_gpu_agent_not_cpu():
    # Must take the GPU agent's 256, never the CPU agent's 96.
    assert parse_rocminfo_cu_count(ROCMINFO) == 256
    assert parse_rocminfo_cu_count(ROCMINFO, gfx="gfx950") == 256


def test_probe_prefers_matching_arch_among_multiple_gpus():
    text = ROCMINFO + """
*******
Agent 3
*******
  Name:                    gfx942
  Device Type:             GPU
  Compute Unit:            304
"""
    assert parse_rocminfo_cu_count(text, gfx="gfx942") == 304   # matches the requested arch
    assert parse_rocminfo_cu_count(text) == 256                 # else first GPU agent


def test_probe_returns_none_without_gpu_agent():
    assert parse_rocminfo_cu_count("Agent 1\n  Device Type: CPU\n  Compute Unit: 96") is None
    assert parse_rocminfo_cu_count("") is None


def test_kb_fallback():
    assert cu_count_from_kb("gfx950") == 256
    assert cu_count_from_kb("amdgcn-amd-amdhsa--gfx942:sramecc+") == 304   # substring match
    assert cu_count_from_kb("unknown-arch") is None
    assert cu_count_from_kb(None) is None


def test_resolve_prefers_probe_over_kb():
    # A (hypothetically harvested) gfx950 die reporting 240 CUs must beat the KB's 256.
    text = "Agent\n  Name: gfx950\n  Device Type: GPU\n  Compute Unit: 240"
    assert resolve_cu_count("gfx950", rocminfo_text=text) == 240


def test_resolve_falls_back_to_kb_then_default():
    assert resolve_cu_count("gfx950", rocminfo_text=None) == 256          # KB
    assert resolve_cu_count("gfx942", rocminfo_text="garbage") == 304     # KB (probe empty)
    assert resolve_cu_count("weird", rocminfo_text=None) == DEFAULT_CU_COUNT
    assert resolve_cu_count(None) == DEFAULT_CU_COUNT


def test_kb_is_shared_with_parser_module():
    # rocprofv3 re-exports the same table (single source of truth).
    from kernel_agents.mcp_server.parsers.rocprofv3 import CU_COUNTS as PARSER_CU
    assert PARSER_CU is CU_COUNTS
