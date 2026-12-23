#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Parse Kineto (.json / .json.gz) traces produced by Miles training and SGLang rollout.

Improvements (post Round-1 review):
- Fixed classify_kernel() ordering: hipBLASLt/Tensile `Cijk_` and GEMM rules run BEFORE
  Logprob/Softmax/Loss, and bare `"nll"` substring is replaced by `"nll_loss"` so Tensile
  kernel names containing `ONLL1`/`SNLL0` are never misclassified as Logprob.
- Correlation-based CPU->GPU attribution: maps GPU kernels via `correlation` ID to their
  enclosing `user_annotation` (`RECOMPUTE_FWD`, `MOE_EXPERTS_FWD`, `MOE_EXPERTS_BWD`, etc.)
  and `cpu_op` (`name` + `Input Dims`), enabling exact splits for:
    (1) Activation Recompute vs Forward vs True Backward vs Optimizer
    (2) MoE Grouped GEMM vs Dense GEMM (for hipBLASLt `Cijk_` kernels)
- Archives full kernel-level aggregated CSV (`<trace>_kernels.csv`) alongside compact
  `trace_summaries.json` (Top-30 kernels + category & attribution breakdowns) to shared NFS.
"""

import argparse
import bisect
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def open_trace(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def classify_kernel(name: str) -> str:
    lo = name.lower()
    if any(
        k in lo
        for k in (
            "rccl",
            "nccl",
            "allreduce",
            "allgather",
            "reducescatter",
            "alltoall",
            "broadcast",
            "p2p",
            "custom_ar",
            "cross_device",
        )
    ):
        return "Comm (RCCL/A2A/AR)"
    if any(
        k in lo
        for k in (
            "moe",
            "grouped",
            "topk",
            "routing",
            "permute",
            "unpermute",
            "sort_chunk",
            "expert",
        )
    ):
        return "MoE (GroupedGEMM/Route/Permute)"
    if any(
        k in lo
        for k in (
            "gdn",
            "delta",
            "gated_delta",
            "causal_conv",
            "conv1d",
            "fla",
            "chunk_bwd",
            "chunk_fwd",
            "fused_recurrent",
            "l2norm",
            "solve_tril",
            "wy_repr",
            "recompute_w_u",
            "fused_qkv_split",
            "fused_qkvzba",
        )
    ):
        return "GDN / LinearAttn (FLA/Conv1d)"
    if any(
        k in lo
        for k in (
            "flash",
            "fmha",
            "paged_attn",
            "paged_attention",
            "decode_attn",
            "extend_attn",
            "attention",
            "mha",
            "ck_tile_fmha",
            "aiter_pa",
            "unified_attention",
        )
    ):
        return "Full Attention (FA/Paged/CK)"
    if any(
        k in lo
        for k in (
            "rmsnorm",
            "rms_norm",
            "layernorm",
            "layer_norm",
            "rotary",
            "rope",
            "silu",
            "swiglu",
            "act_and_mul",
            "fused_add",
            "fused_gate_sigmoid",
            "mul_sigmoid",
        )
    ):
        return "Norm / RoPE / Activation"
    if any(k in lo for k in ("adam", "multi_tensor", "fused_adam", "clip_grad")):
        return "Optimizer / GradClip"
    # GEMM BEFORE Logprob/Softmax so Tensile `Cijk_*ONLL1*` / `SNLL0` never match nll
    if any(
        k in lo
        for k in (
            "cijk_",
            "gemm",
            "hipblas",
            "rocblas",
            "ck_gemm",
            "skinny",
            "matmul",
            "bmm",
            "splitk",
            "wgrad",
            "dgrad",
        )
    ):
        return "Dense GEMM (hipBLASLt/CK)"
    if any(
        k in lo
        for k in (
            "softmax",
            "cross_entropy",
            "log_softmax",
            "nll_loss",
            "logprob",
            "vocab_parallel",
            "lm_head",
            "cunn_softmax",
        )
    ):
        return "Logprob / Softmax / Loss"
    if any(
        k in lo
        for k in (
            "memcpy",
            "memset",
            "copy",
            "cat",
            "slice",
            "index",
            "gather",
            "scatter",
            "transpose",
        )
    ):
        return "Memory / Copy / Layout"
    return "Elementwise / Other"


def _find_enclosing(intervals_for_tid, starts_for_tid, ts: float):
    """Return list of enclosing intervals (start, end, name, dims) covering `ts`."""
    if not intervals_for_tid:
        return []
    idx = bisect.bisect_right(starts_for_tid, ts)
    # Scan backwards a bounded window (nested stacks rarely exceed 64 frames)
    out = []
    lo = max(0, idx - 128)
    for j in range(idx - 1, lo - 1, -1):
        s, e, nm, dims = intervals_for_tid[j]
        if s <= ts <= e:
            out.append((s, e, nm, dims))
    return out


def _infer_gemm_subkind(enclosing_annots, enclosing_ops) -> str:
    """Distinguish MoE Grouped GEMM vs Dense GEMM using annotations and cpu_op names/shapes."""
    for _, _, nm, _ in enclosing_annots:
        if "MOE_EXPERTS" in nm:
            return "MoE Grouped GEMM"
    for _, _, nm, dims in enclosing_ops:
        lo = nm.lower()
        if any(k in lo for k in ("grouped", "moe", "expert")):
            return "MoE Grouped GEMM"
        # Check TE / aten mm shapes for Qwen3.5-35B-A3B:
        # MoE expert weights per rank (EP4, 64 experts/rank): [1024, 2048] or [2048, 512] with small M_e (< 4096)
        # Note: shared expert also uses [1024, 2048] & [2048, 512] but with full micro-batch M (>= 4096, typically 8192-16384)
        if dims and any(k in lo for k in ("mm", "linear", "gemm", "addmm")):
            flat_2d = [d for d in dims if isinstance(d, list) and len(d) == 2]
            if len(flat_2d) >= 2:
                has_moe_w = any(set(d) in ({512, 2048}, {1024, 2048}) for d in flat_2d[:2])
                if has_moe_w:
                    other_dims = [x for d in flat_2d[:2] for x in d if x not in (512, 1024, 2048)]
                    # Expert token count per expert in EP4 Top-8: avg M*8/256 = M/32 (~256-512 tokens)
                    if other_dims and max(other_dims) < 3500:
                        return "MoE Grouped GEMM (shape-inferred)"
    return "Dense GEMM"


def parse_single_trace(path: Path) -> tuple[dict, list[dict]]:
    data = open_trace(path)
    events = data.get("traceEvents", []) if isinstance(data, dict) else data

    corr_to_rt = {}
    cpu_ops_by_tid = defaultdict(list)
    annots_by_tid = defaultdict(list)
    gpu_kernels = []

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        ts = float(ev.get("ts", 0.0))
        tid = ev.get("tid")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "conc_kernel"):
            gpu_kernels.append(ev)
        elif cat == "user_annotation":
            annots_by_tid[tid].append((ts, ts + dur, ev.get("name", ""), None))
        elif cat == "cpu_op":
            args = ev.get("args", {})
            dims = args.get("Input Dims")
            cpu_ops_by_tid[tid].append((ts, ts + dur, ev.get("name", ""), dims))
        elif cat in ("cuda_runtime", "hip_runtime", "runtime"):
            corr = ev.get("args", {}).get("correlation")
            if corr is not None:
                corr_to_rt[corr] = (ts, tid, ev.get("name", ""))

    # Sort intervals for binary search
    op_starts = {}
    for tid, lst in cpu_ops_by_tid.items():
        lst.sort(key=lambda x: x[0])
        op_starts[tid] = [x[0] for x in lst]

    annot_starts = {}
    for tid, lst in annots_by_tid.items():
        lst.sort(key=lambda x: x[0])
        annot_starts[tid] = [x[0] for x in lst]

    # Aggregate GPU kernels + attributions
    k_stats = defaultdict(lambda: {"count": 0, "total_us": 0.0, "cat": "", "attr_counts": defaultdict(float)})
    cat_stats = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    phase_attr = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    gemm_split = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    annot_gpu = defaultdict(lambda: {"count": 0, "total_us": 0.0})

    total_gpu_us = 0.0
    t_min, t_max = float("inf"), 0.0
    correlated_count = 0

    for ev in gpu_kernels:
        name = ev.get("name", "unknown")
        dur = float(ev.get("dur", 0.0))
        ts = float(ev.get("ts", 0.0))
        t_min = min(t_min, ts)
        t_max = max(t_max, ts + dur)
        base_cat = classify_kernel(name)

        # Correlation lookup
        corr = ev.get("args", {}).get("correlation")
        enc_annots = []
        enc_ops = []
        if corr is not None and corr in corr_to_rt:
            correlated_count += 1
            rt_ts, rt_tid, _ = corr_to_rt[corr]
            enc_annots = _find_enclosing(annots_by_tid.get(rt_tid), annot_starts.get(rt_tid), rt_ts)
            enc_ops = _find_enclosing(cpu_ops_by_tid.get(rt_tid), op_starts.get(rt_tid), rt_ts)

        annot_names = [a[2] for a in enc_annots]
        for an in set(annot_names):
            annot_gpu[an]["count"] += 1
            annot_gpu[an]["total_us"] += dur

        # Determine execution phase (Recompute vs Forward vs Backward vs Optimizer)
        if any("RECOMPUTE_FWD" in an for an in annot_names):
            ph = "Activation Recompute"
        elif any("ACTOR_BWD" in an for an in annot_names):
            ph = "Backward (excl. Recompute)"
        elif any("ACTOR_FWD" in an or "REFLP_FWD" in an for an in annot_names):
            ph = "Forward"
        elif any("OPTIMIZER_STEP" in an for an in annot_names) or base_cat == "Optimizer / GradClip":
            ph = "Optimizer"
        else:
            ph = "Unannotated"
        phase_attr[ph]["count"] += 1
        phase_attr[ph]["total_us"] += dur

        # Refine Dense GEMM vs MoE Grouped GEMM using correlation
        final_cat = base_cat
        if base_cat == "Dense GEMM (hipBLASLt/CK)":
            sub = _infer_gemm_subkind(enc_annots, enc_ops)
            gemm_split[sub]["count"] += 1
            gemm_split[sub]["total_us"] += dur
            if sub.startswith("MoE Grouped GEMM"):
                final_cat = "MoE (GroupedGEMM/Route/Permute)"
        elif base_cat == "MoE (GroupedGEMM/Route/Permute)" and any(
            x in name.lower() for x in ("gemm", "grouped")
        ):
            gemm_split["MoE Grouped GEMM (kernel-name)"]["count"] += 1
            gemm_split["MoE Grouped GEMM (kernel-name)"]["total_us"] += dur

        k_stats[name]["count"] += 1
        k_stats[name]["total_us"] += dur
        k_stats[name]["cat"] = final_cat
        k_stats[name]["attr_counts"][ph] += dur
        cat_stats[final_cat]["count"] += 1
        cat_stats[final_cat]["total_us"] += dur
        total_gpu_us += dur

    # Collect high-frequency GEMM/Linear/MoE CPU op input shapes
    shape_stats = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    for ev in events:
        if ev.get("ph") != "X" or str(ev.get("cat", "")).lower() != "cpu_op":
            continue
        name = ev.get("name", "")
        lo = name.lower()
        if any(
            k in lo
            for k in (
                "mm",
                "linear",
                "gemm",
                "moe",
                "grouped",
                "gdn",
                "delta",
                "conv1d",
                "flash",
                "attn",
                "softmax",
                "cross_entropy",
            )
        ):
            dims = ev.get("args", {}).get("Input Dims")
            if dims:
                key = f"{name} | {dims[:3]}"
                shape_stats[key]["count"] += 1
                shape_stats[key]["total_us"] += float(ev.get("dur", 0.0))

    all_kernels_sorted = sorted(
        [
            {
                "name": k,
                "category": v["cat"],
                "dominant_phase": max(v["attr_counts"].items(), key=lambda x: x[1])[0]
                if v["attr_counts"]
                else "Unannotated",
                "count": v["count"],
                "total_ms": round(v["total_us"] / 1000.0, 3),
                "avg_us": round(v["total_us"] / max(v["count"], 1), 2),
                "pct": round(100.0 * v["total_us"] / max(total_gpu_us, 1e-9), 2),
            }
            for k, v in k_stats.items()
        ],
        key=lambda x: x["total_ms"],
        reverse=True,
    )

    cat_summary = sorted(
        [
            {
                "category": c,
                "count": v["count"],
                "total_ms": round(v["total_us"] / 1000.0, 3),
                "pct": round(100.0 * v["total_us"] / max(total_gpu_us, 1e-9), 2),
            }
            for c, v in cat_stats.items()
        ],
        key=lambda x: x["total_ms"],
        reverse=True,
    )

    phase_summary = sorted(
        [
            {
                "phase": p,
                "count": v["count"],
                "total_ms": round(v["total_us"] / 1000.0, 3),
                "pct": round(100.0 * v["total_us"] / max(total_gpu_us, 1e-9), 2),
            }
            for p, v in phase_attr.items()
        ],
        key=lambda x: x["total_ms"],
        reverse=True,
    )

    gemm_summary = sorted(
        [
            {
                "kind": g,
                "count": v["count"],
                "total_ms": round(v["total_us"] / 1000.0, 3),
                "pct_of_total_gpu": round(100.0 * v["total_us"] / max(total_gpu_us, 1e-9), 2),
            }
            for g, v in gemm_split.items()
        ],
        key=lambda x: x["total_ms"],
        reverse=True,
    )

    annot_summary = sorted(
        [
            {
                "annotation": a,
                "count": v["count"],
                "total_ms": round(v["total_us"] / 1000.0, 3),
                "pct": round(100.0 * v["total_us"] / max(total_gpu_us, 1e-9), 2),
            }
            for a, v in annot_gpu.items()
        ],
        key=lambda x: x["total_ms"],
        reverse=True,
    )[:30]

    top_shapes = sorted(
        [
            {"op_and_dims": k, "count": v["count"], "cpu_ms": round(v["total_us"] / 1000.0, 2)}
            for k, v in shape_stats.items()
        ],
        key=lambda x: x["count"],
        reverse=True,
    )[:40]

    summary = {
        "file": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "num_gpu_kernels": len(gpu_kernels),
        "num_unique_kernels": len(all_kernels_sorted),
        "correlated_kernels": correlated_count,
        "total_gpu_kernel_ms": round(total_gpu_us / 1000.0, 2),
        "wall_span_ms": round((t_max - t_min) / 1000.0, 2) if t_max > t_min else 0.0,
        "categories": cat_summary,
        "phase_attribution": phase_summary,
        "gemm_split": gemm_summary,
        "annotations": annot_summary,
        "top_kernels": all_kernels_sorted[:30],
        "top_op_shapes": top_shapes,
    }
    return summary, all_kernels_sorted


def write_kernel_csv(csv_path: Path, kernels: list[dict]):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "category", "dominant_phase", "count", "total_ms", "avg_us", "pct", "name"])
        for idx, k in enumerate(kernels, 1):
            w.writerow(
                [
                    idx,
                    k["category"],
                    k["dominant_phase"],
                    k["count"],
                    k["total_ms"],
                    k["avg_us"],
                    k["pct"],
                    k["name"],
                ]
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", required=True)
    p.add_argument("--rollout-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    csv_dir = out_dir / "kernel_csvs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for label, base in [("train", Path(args.train_dir)), ("rollout", Path(args.rollout_dir))]:
        if not base.exists():
            continue
        files = sorted(list(base.rglob("*.json")) + list(base.rglob("*.json.gz")))
        print(f"[analyze_traces] {label}: found {len(files)} trace files in {base}", flush=True)
        for fp in files:
            # Skip non-Kineto metadata json files
            if fp.name.endswith("verification.json") or fp.name.endswith("summary.json"):
                continue
            rel = str(fp.relative_to(base))
            try:
                res, full_kernels = parse_single_trace(fp)
                key = f"{label}/{rel}"
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{label}_{fp.stem.replace('.json', '')}")
                csv_path = csv_dir / f"{safe}_kernels.csv"
                write_kernel_csv(csv_path, full_kernels)
                res["kernel_csv"] = f"kernel_csvs/{csv_path.name}"
                all_summaries[key] = res
                print(
                    f"  parsed {key}: {res['num_gpu_kernels']} kernels ({res['num_unique_kernels']} unique, "
                    f"{res['correlated_kernels']} correlated), {res['total_gpu_kernel_ms']} ms GPU, "
                    f"span {res['wall_span_ms']} ms -> {csv_path.name}",
                    flush=True,
                )
            except Exception as e:
                print(f"  WARN failed {fp}: {e}", flush=True)

    out_json = out_dir / "trace_summaries.json"
    with open(out_json, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"[analyze_traces] Wrote {out_json} ({len(all_summaries)} traces)", flush=True)


if __name__ == "__main__":
    main()
