# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Roofline analysis for tuned GEMM/MoE kernels — a first-class campaign step.

Given a kernel's shape and measured time, classify it memory- vs compute-bound,
report how close it runs to the Max-Achievable roofline (NOT vendor peak — see
the `roofline_use_maf_not_peak` skill), and recommend the RIGHT lever:

  - memory-bound & far from the HBM roofline  → FUSION (cut HBM passes:
    quant+GEMM epilogue, gate+up shared activation load). Tile-tuning a single
    GEMM cannot reach the roofline here — the traffic, not the math, is the wall.
  - compute-bound & far from the FLOP roofline → tile / pipeline / occupancy tune.
  - near the roofline                          → limited headroom; look elsewhere.

This is what turns "we tuned the GEMM" into "we know whether tuning was even the
right move, or whether a fusion/rewrite is needed." Pure + unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from kernel_agents.pipeline.hardware import DEFAULT_CU_COUNT

# A kernel achieving < this fraction of its MAF roofline has real headroom (fuse /
# tune / switch); at or above it is "near roofline". Single source of truth — the
# analyzers and kernel_analysis.merge all key off this so the
# threshold can't drift between them.
ROOFLINE_FRAC = 0.6


@dataclass(frozen=True)
class ArchPeak:
    """Vendor peaks + Max-Achievable fractions for one accelerator."""

    name: str
    hbm_tbs: float          # peak HBM bandwidth, TB/s
    fp8_pflops: float       # peak DENSE fp8 (e4m3) matrix PFLOPS
    bf16_pflops: float      # peak dense bf16/fp16 matrix PFLOPS
    fp4_pflops: float = 0.0       # peak DENSE fp4 (mxfp4) matrix PFLOPS; 0 → fall back to fp8
    maf_flops_frac: float = 0.5   # MAF ≈ 50% of vendor peak FLOPS (roofline_use_maf_not_peak)
    maf_bw_frac: float = 0.8      # achievable HBM ≈ 80% of peak in a saturating kernel


# gfx950 / MI355X (CDNA4): HBM3E ~8 TB/s; dense fp8 ~5 PFLOPS, bf16 ~2.5 PFLOPS,
# fp4/mxfp4 ~10 PFLOPS (≈2× fp8 — measuring an MXFP4 GEMM against the fp8 peak
# would understate its compute headroom by 2×).
GFX950 = ArchPeak("gfx950/MI355X", hbm_tbs=8.0, fp8_pflops=5.0, bf16_pflops=2.5,
                  fp4_pflops=10.0)

# gfx942 / MI300X (CDNA3): HBM3 ~5.3 TB/s; dense fp8 ~2.6 PFLOPS, bf16 ~1.3 PFLOPS; no native fp4.
GFX942 = ArchPeak("gfx942/MI300X", hbm_tbs=5.3, fp8_pflops=2.6, bf16_pflops=1.3)

# Resolve a GPU_TARGET string (e.g. "gfx950") to its peak table. Prefix-matched so
# gfx95* / gfx94* variants map correctly; defaults to GFX950 (the current target).
ARCH_BY_NAME = {"gfx950": GFX950, "gfx942": GFX942}


def arch_for(name: str) -> ArchPeak:
    """Best-effort GPU_TARGET -> ArchPeak (prefix match; GFX950 default)."""
    n = (name or "").lower()
    for k, v in ARCH_BY_NAME.items():
        if n.startswith(k[:5]):  # gfx95 / gfx94
            return v
    return GFX950


# One weight-element size (bytes) per quantization, so BOTH entry points route the
# dtype→peak decision through the same _peak_flops() rule (they used to diverge:
# analyze_gemm keyed on w_dtype_bytes<=1.0, analyze_measured on a dtype-name set,
# and both mapped fp4 to the fp8 peak).
_DTYPE_BYTES = {"fp4": 0.5, "mxfp4": 0.5, "fp8": 1.0, "mxfp8": 1.0, "int8": 1.0,
                "bf16": 2.0, "fp16": 2.0}


def _peak_flops(arch: ArchPeak, w_bytes: float) -> float:
    """Peak dense matrix FLOPS for the weight element size (bytes)."""
    if w_bytes <= 0.5:      # fp4 / mxfp4
        return (arch.fp4_pflops or arch.fp8_pflops) * 1e15
    if w_bytes <= 1.0:      # fp8 / int8
        return arch.fp8_pflops * 1e15
    return arch.bf16_pflops * 1e15   # bf16 / fp16


# ── Agent-facing lever advice: ONE source of truth, cited by every steering site (the
# roofline directive here, the loop's _bottleneck_directive, and the PMC occupancy diagnosis)
# so the wording can't drift across layers. The concurrency advice is parameterized by the
# real (probed) CU count; the others are fixed.
COMPUTE_LEVER = ("Raise MFMA utilization: tune BLOCK_M/N/K and num_warps, feed the accumulator "
                 "directly, and cut redundant scalar/address math.")
MEMORY_LEVER = ("Cut HBM traffic: vectorize global loads/stores, raise num_stages to pipeline "
                "loads, improve L2 reuse / block-swizzle, avoid re-reading operands.")


def concurrency_lever(cu_count: int = DEFAULT_CU_COUNT) -> str:
    """The occupancy remediation for a launch-starved (skinny-M) kernel."""
    return (f"EXPOSE CONCURRENCY — raise the launched workgroup count toward the {cu_count} CUs "
            "via smaller BLOCK_N (N-tiling) and/or split-K (K fan-out); the two compose "
            "multiplicatively. Then cut redundant HBM passes (contention-free split-K workspace "
            "+ a separately-tuned reduce kernel; avoid re-reading operands). MFMA tile / "
            "num_warps tweaks alone will NOT move a launch-starved kernel.")


def roofline_directive(analysis: dict, *, roofline_frac: float = ROOFLINE_FRAC,
                       cu_count: int = DEFAULT_CU_COUNT) -> str:
    """Turn an ``analyze_gemm`` result into a quantified, SINGLE-KERNEL steering directive
    for the agent's next edit.

    This is distinct from ``_verdict`` (which gives workload-level advice — "fuse across
    ops", "share the activation across gate+up" — that a standalone kernel-optimization task
    cannot act on). Here we quantify the gap to the MAF floor and name the in-kernel lever,
    and — crucially for skinny-M decode GEMMs — steer a launch-starved memory-bound kernel to
    EXPOSE CONCURRENCY (more workgroups) rather than vectorize loads, because occupancy, not
    bandwidth efficiency, is what these kernels actually hit first.

    Returns "" when the analysis is missing the fields it needs (caller injects nothing).
    """
    bound = analysis.get("bound")
    frac = analysis.get("roofline_frac")
    if bound is None or frac is None or frac <= 0:
        return ""
    pct = frac * 100.0
    gap = 1.0 / frac
    gapstr = f"~{gap:.1f}x above the MAF floor" if gap >= 1.05 else "at the MAF floor"
    M = analysis.get("M")
    small_m = isinstance(M, int) and 0 < M <= 64

    if bound == "memory":
        bw = analysis.get("achieved_bw_tbs")
        lead = f"MEMORY-BOUND at {pct:.0f}% of achievable HBM bandwidth"
        lead += f" ({bw:.2f} TB/s)" if bw else ""
        lead += f", {gapstr}."
        if frac >= roofline_frac:
            return lead + " Near the HBM roofline — the only real lever left is FEWER BYTES moved."
        if small_m:
            return (lead + f" M={M} is small, so you are almost certainly OCCUPANCY-limited "
                    f"(too few workgroups to fill the {cu_count} CUs). Highest-leverage lever: "
                    + concurrency_lever(cu_count))
        return lead + " " + MEMORY_LEVER

    tf = analysis.get("achieved_tflops")
    lead = f"COMPUTE-BOUND at {pct:.0f}% of the MAF FLOP roofline"
    lead += f" ({tf:.1f} TFLOP/s)" if tf else ""
    lead += f", {gapstr}."
    if frac >= roofline_frac:
        return lead + " Near the FLOP roofline — limited headroom."
    return lead + " " + COMPUTE_LEVER


def _roofline_core(flops: float, total_bytes: float, us: float,
                   peak_flops: float, arch: ArchPeak) -> tuple:
    """Shared MAF-roofline math: returns (ai, ridge, bound, ach_flops, ach_bw, frac)."""
    ai = flops / total_bytes
    maf_flops = peak_flops * arch.maf_flops_frac
    maf_bw = arch.hbm_tbs * 1e12 * arch.maf_bw_frac
    ridge = maf_flops / maf_bw
    bound = "compute" if ai > ridge else "memory"
    t = us * 1e-6
    ach_flops = flops / t
    ach_bw = total_bytes / t
    frac = (ach_flops / maf_flops) if bound == "compute" else (ach_bw / maf_bw)
    return ai, ridge, bound, ach_flops, ach_bw, frac


def _verdict(bound: str, frac: float, fuse_threshold: float) -> str:
    """The single source of truth for the roofline lever recommendation."""
    if bound == "memory":
        if frac < fuse_threshold:
            return ("FUSE — memory-bound and below the HBM roofline; cut HBM passes "
                    "(fold quant into the GEMM epilogue, share the activation load "
                    "across gate+up). Tile-tuning one GEMM will not reach the roofline.")
        return ("AT HBM ROOFLINE — memory-bound and near achievable bandwidth; the only "
                "lever is FEWER BYTES (lower-precision weights, e.g. MXFP4), not tuning "
                "or fusion.")
    if frac < fuse_threshold:
        return ("TUNE — compute-bound and below the FLOP roofline; raise MFMA "
                "utilization via tile / pipeline / occupancy tuning.")
    return "NEAR ROOFLINE — compute-bound and near the FLOP roofline; limited headroom."


def analyze_gemm(M: int, N: int, K: int, us: float, *,
                 w_dtype_bytes: float = 1.0, a_dtype_bytes: float = 1.0,
                 o_dtype_bytes: float = 2.0, arch: ArchPeak = GFX950,
                 fuse_threshold: float = ROOFLINE_FRAC) -> dict:
    """Roofline verdict for one GEMM (M×N×K) measured at ``us`` microseconds.

    Bytes model: weight N·K + activation M·K + output M·N (weight-dominated at
    the small M of decode). Returns AI, bound type, achieved fraction of the MAF
    roofline, and a lever recommendation.
    """
    if us <= 0 or M <= 0 or N <= 0 or K <= 0:
        raise ValueError("M,N,K,us must be positive")
    flops = 2.0 * M * N * K
    total_bytes = (N * K * w_dtype_bytes) + (M * K * a_dtype_bytes) + (M * N * o_dtype_bytes)
    peak_flops = _peak_flops(arch, w_dtype_bytes)
    ai, ridge, bound, ach_flops, ach_bw, frac = _roofline_core(
        flops, total_bytes, us, peak_flops, arch)
    rec = _verdict(bound, frac, fuse_threshold)

    return {
        "M": M, "N": N, "K": K, "us": us,
        "ai_flop_per_byte": round(ai, 2),
        "ridge_flop_per_byte": round(ridge, 1),
        "bound": bound,
        "achieved_tflops": round(ach_flops / 1e12, 1),
        "achieved_bw_tbs": round(ach_bw / 1e12, 2),
        "roofline_frac": round(frac, 3),
        "recommendation": rec,
    }


def analyze_measured(flops: float, hbm_bytes: float, us: float, *,
                     dtype: str = "fp8", arch: ArchPeak = GFX950,
                     fuse_threshold: float = ROOFLINE_FRAC) -> dict:
    """Assumption-free roofline from MEASURED HBM traffic (rocprofv3 FETCH_SIZE +
    WRITE_SIZE) and measured time — no analytic byte model, no active-expert guess.

    Use this for MoE / gather kernels where the byte count can't be derived by hand:
    profile the kernel, sum FETCH_SIZE+WRITE_SIZE bytes for its dispatches, pass
    them here with the (known) FLOPs. Verdict logic matches analyze_gemm().
    """
    if us <= 0 or hbm_bytes <= 0 or flops <= 0:
        raise ValueError("flops, hbm_bytes, us must be positive")
    peak_flops = _peak_flops(arch, _DTYPE_BYTES.get(dtype, 2.0))
    ai, _ridge, bound, ach_flops, ach_bw, frac = _roofline_core(
        flops, hbm_bytes, us, peak_flops, arch)
    rec = _verdict(bound, frac, fuse_threshold)

    return {
        "flops": flops, "hbm_bytes": hbm_bytes, "us": us,
        "ai_flop_per_byte": round(ai, 2),
        "bound": bound,
        "achieved_tflops": round(ach_flops / 1e12, 1),
        "achieved_bw_tbs": round(ach_bw / 1e12, 2),
        "roofline_frac": round(frac, 3),
        "recommendation": rec,
    }


def analyze_tuned_gemm_rows(rows: list[dict], *, w_dtype_bytes: float = 1.0,
                            arch: ArchPeak = GFX950) -> list[dict]:
    """Analyze a list of {M,N,K,us} rows (e.g. parsed from a tuned GEMM CSV).

    Sorted worst-first by roofline fraction so the biggest headroom surfaces on top.
    """
    out = [analyze_gemm(int(r["M"]), int(r["N"]), int(r["K"]), float(r["us"]),
                        w_dtype_bytes=w_dtype_bytes, arch=arch) for r in rows]
    return sorted(out, key=lambda d: d["roofline_frac"])
