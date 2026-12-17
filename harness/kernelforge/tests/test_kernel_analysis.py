# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for kernel analysis = implementation inspection + roofline."""
from __future__ import annotations

from kernel_agents.pipeline.kernel_analysis import (
    IMPL_INSPECTION_CHECKLIST,
    merge,
)


def test_checklist_covers_capture_and_fusion_and_backend():
    ids = {c["id"] for c in IMPL_INSPECTION_CHECKLIST}
    assert {"graph_capture_host_sync", "fusion_boundary", "backend_variant",
            "dtype_layout_quant", "occupancy_limiter", "hbm_traffic_reuse"} <= ids
    # every item ships grep hints so the inspection is actionable
    assert all(c["grep"] for c in IMPL_INSPECTION_CHECKLIST)


def test_host_sync_finding_outranks_perf():
    # the DSA-decode case: roofline says the kernel is fine, but inspection
    # found a D2H scheduler → capture_fix must win over any perf lever
    a = merge("mla_decode_fwd",
              roofline={"bound": "memory", "roofline_frac": 0.9},
              impl_findings=[{"id": "graph_capture_host_sync",
                              "detail": "get_mla_metadata_v1 D2H", "evidence": "ops/attention.py"}])
    assert a.lever == "capture_fix"


def test_memory_bound_with_fusion_boundary_recommends_fuse():
    a = merge("a8w8_gemm",
              roofline={"bound": "memory", "roofline_frac": 0.3},
              impl_findings=[{"id": "fusion_boundary", "detail": "separate per-group quant kernel"}])
    assert a.lever == "fuse"


def test_backend_variant_below_roofline_switches():
    a = merge("sparse_mla_fwd",
              roofline={"bound": "memory", "roofline_frac": 0.3},
              impl_findings=[{"id": "backend_variant", "detail": "gluon-triton available"}])
    assert a.lever == "backend_switch"


def test_at_roofline_no_impl_finding_is_none():
    a = merge("moe_gemm", roofline={"bound": "memory", "roofline_frac": 0.85}, impl_findings=[])
    assert a.lever == "none"


def test_compute_bound_tunes():
    a = merge("gemm_prefill", roofline={"bound": "compute", "roofline_frac": 0.29}, impl_findings=[])
    assert a.lever == "tune"
