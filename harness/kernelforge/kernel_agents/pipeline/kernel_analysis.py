# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernel analysis = implementation inspection + roofline.

A hot kernel is analyzed on TWO axes that neither subsumes:

  - ROOFLINE (pipeline.roofline): where the wall is — memory vs compute, % of the
    Max-Achievable peak, and the FUSE/TUNE/dtype verdict.
  - IMPLEMENTATION INSPECTION: read the kernel + its dispatch source and check the
    things profiling can never show — host syncs that break CUDA-graph capture,
    redundant HBM passes / fusion boundaries, dtype/layout/quant constraints,
    faster backend variants, occupancy limiters.

The two are crossed into a single lever recommendation. This module provides the
inspection CHECKLIST (what to look for + how to grep it) and a merge() that turns
{roofline verdict + inspection findings} into an action — so the profiler/agent
produces a complete analysis instead of a profiling-only one.

Grounded in the GLM-5.2 FP8 run: roofline said the MLA-decode kernel was
fine (23 us eager), yet it aborted under graph capture — only source inspection
(a D2H host-side scheduler `get_mla_metadata_v1`) revealed the real lever.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kernel_agents.pipeline.roofline import ROOFLINE_FRAC

# What to inspect in a kernel's implementation, and how to find it. Each item:
# (id, what it finds, grep hints). These are the checks profiling/roofline miss.
IMPL_INSPECTION_CHECKLIST: list[dict] = [
    {"id": "graph_capture_host_sync",
     "finds": "host syncs that abort CUDA-graph capture (D2H reads, dynamic grid from host values)",
     "grep": [r"\.item\(", r"\.cpu\(", r"\.tolist", r"hipMemcpy.*DtoH", r"grid\s*=.*int\(", r"\.numpy\("]},
    {"id": "hbm_traffic_reuse",
     "finds": "redundant HBM passes / no LDS reuse (fusion targets for memory-bound kernels)",
     "grep": [r"global_load", r"HBM", r"ds_read|ds_write|LDS|shared", r"re-?read|reload"]},
    {"id": "fusion_boundary",
     "finds": "separate quant/dequant/activation kernels that could fold into GEMM epilogue/prologue",
     "grep": [r"quant", r"dequant", r"scaled_quant", r"epilogue|prologue", r"silu|gelu|act"]},
    {"id": "dtype_layout_quant",
     "finds": "preshuffle / block-scale granularity / supported (q,kv,nhead) combos",
     "grep": [r"preshuffle|bpreshuffle", r"block.?scale|per_1x\d+", r"e4m3|e5m2|fp8|mxfp4", r"check_support|nhead"]},
    {"id": "backend_variant",
     "finds": "a faster backend impl exists (gluon-triton>triton>tilelang; asm or library variants)",
     "grep": [r"tilelang|triton|gluon", r"libtype|backend", r"asm|2stages|tile|blaslt"]},
    {"id": "occupancy_limiter",
     "finds": "VGPR/LDS/splitK/waves limiting occupancy (from the source, not just PMC)",
     "grep": [r"VGPR|vgpr|num_vgpr", r"LDS|lds_bytes|shared", r"splitK|split_k|num_kv_split", r"waves_per_eu|occupancy"]},
]

# lever produced by an inspection finding -> what to do
_FINDING_LEVER = {
    "graph_capture_host_sync": "capture_fix",
    "hbm_traffic_reuse": "fuse",
    "fusion_boundary": "fuse",
    "dtype_layout_quant": "dtype",
    "backend_variant": "backend_switch",
    "occupancy_limiter": "tune",
}


@dataclass
class KernelAnalysis:
    kernel: str
    roofline: dict = field(default_factory=dict)     # from roofline.analyze_* (bound, roofline_frac, recommendation)
    impl_findings: list[dict] = field(default_factory=list)  # [{id, detail, evidence}]
    lever: str = ""                                   # merged action
    rationale: str = ""


def merge(kernel: str, roofline: dict, impl_findings: list[dict]) -> KernelAnalysis:
    """Cross the roofline verdict with implementation findings into one lever.

    Precedence: a correctness/capture blocker (host sync) outranks any perf lever —
    a kernel that can't be captured has no usable perf. Otherwise the roofline
    bound picks between fuse (memory-bound) / tune (compute-bound), unless
    inspection surfaced a concrete fusion boundary or a faster backend.
    """
    ids = {f.get("id") for f in impl_findings}
    bound = roofline.get("bound")
    frac = roofline.get("roofline_frac")

    if "graph_capture_host_sync" in ids:
        lever = "capture_fix"
        rationale = ("kernel has a host-sync that breaks CUDA-graph capture — fix "
                     "that first (move out-graph / make device-side); perf is moot until it captures")
    elif "backend_variant" in ids and (frac is None or frac < ROOFLINE_FRAC):
        lever = "backend_switch"
        rationale = "a faster backend variant exists and current is below roofline — switch + re-roofline"
    elif bound == "memory" and (frac is not None and frac < ROOFLINE_FRAC):
        lever = "fuse"
        rationale = "memory-bound and below HBM roofline — cut HBM passes (fusion), not tile tuning"
    elif bound == "memory" and frac is not None and frac >= ROOFLINE_FRAC:
        lever = "dtype" if "dtype_layout_quant" in ids else "none"
        rationale = "at the HBM roofline — only fewer bytes (lower-precision) helps, if in scope"
    elif bound == "compute":
        lever = "tune"
        rationale = "compute-bound below FLOP roofline — tile/pipeline/occupancy tuning"
    else:
        lever = "none"
        rationale = "near roofline and no actionable implementation finding"

    return KernelAnalysis(kernel=kernel, roofline=roofline, impl_findings=impl_findings,
                          lever=lever, rationale=rationale)
