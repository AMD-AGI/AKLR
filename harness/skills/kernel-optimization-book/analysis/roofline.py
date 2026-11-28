#!/usr/bin/env python3
"""The floor of each workload of an AKLR schema, and how close a kernel's time comes to it.

    python analysis/roofline.py <schema.json>                      # the floor per workload
    python analysis/roofline.py <schema.json> --times times.json   # with attainment; times.json maps a workload's
                                                                   # axes text ("m=64") to milliseconds, or is a
                                                                   # KernelForge run_state.json
    python analysis/roofline.py <schema.json> --json               # the same as JSON lines

Judge a kernel by `floor / time` per workload (attainment), never by its speedup over the baseline: a baseline at
90% of the floor leaves 1.1x, one at 20% leaves 5x.

Two numbers per workload:

- **formula**: max(flops / peak MFMA rate, bytes / peak HBM read rate). No kernel can beat it; at calls of a few
  microseconds none can reach it either.
- **measured floor**: what probe kernels that do one part of the call and nothing else read on AKLR's own timer
  (kernel time in a replayed graph, caches flushed before each call, rocprofiler-sdk tracer), fitted over a grid
  of shapes. On that timer a kernel that does nothing reads about 4 us and each further launch adds 3.7 us (on
  the wall clock of a replayed graph the same launch costs 0 to 2 us): a floor on this timer is what a kernel is
  scored against, not what a model step pays. It is the probes' time, not a bound: within about 2 us of the
  timer's cost of one kernel, real kernels have read under it.

The measured floor exists for the ops that were probed: bf16 gemm, fused_moe (fp4 experts) and
fp8_paged_mqa_logits. Each law names the test case that measures it (`checks/`); outside the grid it was fitted
on it is an extrapolation and says so. Any other op gets the formula from the bytes of all its tensors, marked
`generic`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Peaks for the formula, MI355X (gfx950). MFMA on register operands: 1690-1760 TF/s bf16 (checks/probe__gemm_large_m,
# 2026-11-26; a whole GEMM reaches 1476-1512), fp8 3150-3320 TF/s at 12288^3-16384^3 (2026-09-04). HBM read: 6.5-6.9
# TB/s (read-only kernels and the MoE and logits read probes, 2026-11-26).
BF16_FLOPS, FP8_FLOPS, HBM_READ = 1749e12, 3200e12, 6.59e12
# AKLR's timer: an empty kernel, and each further launch in the call (checks/probe__gemm_small_m, three probes agree)
KERNEL_US, EXTRA_LAUNCH_US = 3.95, 3.72
NODE_US = KERNEL_US


def gemm_floor(megabytes: float, gigaflops: float) -> tuple[float, str]:
    """bf16 GEMM on AKLR's timer: the call's bytes read once, or its MFMAs, or the timer's cost of one kernel,
    whichever is largest. Bytes: the read probe's fixed cost (1.20 us, 196-256 workgroups of 4 waves, fitted on
    51-110 MB) plus the bytes at the highest read rate measured. Compute: fitted on N 2304-6144, K 1024-1536,
    m 512-16384 (5-120 GFLOP), residuals within 3%.

    Near the timer's cost of one kernel (m up to a few hundred) this is an estimate, not a bound: an empty kernel
    reads 3.40-4.12 us between processes, a real kernel read under it on one GPU of two, and a probe that reads and
    multiplies (2.47 us + 0.152 us/MB, the law this replaced) was beaten by 13% at 26 MB."""
    read = 1.20 + megabytes * 1e12 / HBM_READ               # the read probe of probe__gemm_small_m's law shapes
    large = 1.76 + gigaflops / 1.749                        # checks/probe__gemm_large_m
    floor = max(KERNEL_US, read, large)
    return floor, "the timer's cost of one kernel (an estimate)" if floor == KERNEL_US else (
        "the bytes, read once (an estimate below ~30 MB)" if floor == read else "compute")


def moe_floor(megabytes: float) -> tuple[float, str]:
    """fused MoE with fp4 experts: the routed experts' weight bytes at a constant rate; the MFMAs (6% of the read)
    hide under it. Fitted on 8-320 tokens, 513 experts, 284-1717 MB; residuals within 2.7 us."""
    return max(KERNEL_US, 9.5 + 0.1457 * megabytes), "the routed experts' bytes"   # checks/probe__fused_moe_inter512


def logits_floor(megabytes_distinct: float, kilo_references: float) -> tuple[float, str]:
    """fp8 paged MQA logits: each distinct page read once, the MFMAs and logit epilogue per page reference partly
    overlapped, the logits stored in the loop. Fitted on batch 1-48, 32 heads, 39-420 MB of distinct pages;
    residuals within 0.7 us, 4% between processes."""
    return (max(KERNEL_US, 2.68 + 0.1613 * megabytes_distinct + 0.1172 * kilo_references),
            "distinct pages read once, plus the work per page reference")   # checks/probe__logits_32_heads


def _itemsize(dtype: str) -> int:
    from aklr.core.contract import semantics

    return semantics.torch_dtypes(dtype)[0].itemsize


def tensor_bytes(contract, point) -> dict[str, int]:
    """Bytes of every tensor of the call that is present at ``point``, by name, from its stored shape."""
    sizes = {}
    for name, dtype in point.dtypes.items():
        if dtype is None:
            continue
        sizes[name] = math.prod(contract.storage_shape_of(name, point)) * _itemsize(dtype)
    return sizes


def _rate(dtype: str) -> float:
    return BF16_FLOPS if dtype in ("bfloat16", "float16", "float32") else FP8_FLOPS


def gemm(contract, point, sizes, request):
    axes = point.axes
    flops = 2 * axes["m"] * axes["n"] * axes["k"]
    byte_count = sum(sizes.values())
    note = "each of a, b (with its scales) and out once"
    if point.dtypes["a"] in ("bfloat16", "float16"):
        floor, why = gemm_floor(byte_count / 1e6, flops / 1e9)
        return flops / BF16_FLOPS, byte_count, note, floor, why
    return flops / _rate(point.dtypes["a"]), byte_count, note + "; not probed for this dtype", None, None


def fused_moe(contract, point, sizes, request):
    axes = point.axes
    routes = axes["n_tokens"] * axes["topk"]
    experts = axes["n_experts"] * (1 - (1 - 1 / axes["n_experts"]) ** routes)  # expected experts named by the routes
    share = experts / axes["n_experts"]
    weights = sum(sizes.get(name, 0) for name in ("w1", "w2", "w1_scale", "w2_scale"))
    rest = sum(size for name, size in sizes.items() if name not in ("w1", "w2", "w1_scale", "w2_scale"))
    gate_up = axes.get("gate_up_rows", 2 * axes["inter_dim"])
    flops = 2 * routes * (axes["model_dim"] * gate_up + axes["inter_dim"] * axes["model_dim"])
    byte_count = share * weights + rest
    note = f"the weights of the {experts:.0f} experts the routes name ({100 * share:.0f}% of them), the rest once"
    floor, why = moe_floor(byte_count / 1e6)
    return flops / FP8_FLOPS, byte_count, note, floor, why


def paged_logits(contract, point, sizes, request):
    import torch

    call = request.assemble_call(request.compose_inputs(None, "cpu"), "cpu")
    lengths, table = call["context_lens"].long(), call["block_tables"].long()
    page_tokens = call["kv_cache"].shape[1]
    page_bytes = sizes["kv_cache"] // call["kv_cache"].shape[0]
    named = torch.cat([table[i, : math.ceil(int(lengths[i]) / page_tokens)] for i in range(lengths.numel())])
    distinct = int(torch.unique(named).numel())
    tokens = int(lengths.sum())
    flops = 2 * tokens * point.axes["n_heads"] * call["q"].shape[-1]
    rest = sum(size for name, size in sizes.items() if name not in ("kv_cache", "logits")) + tokens * 4
    ratio = named.numel() / distinct
    note = (f"each of the {distinct} distinct KV pages once; the requests name {named.numel()} pages, {ratio:.2f} "
            f"references a page (read per request that is {named.numel() * page_bytes / 1e6:.0f} MB, not "
            f"{distinct * page_bytes / 1e6:.0f} MB)")
    floor, why = logits_floor(distinct * page_bytes / 1e6, named.numel() / 1e3)
    return flops / FP8_FLOPS, distinct * page_bytes + rest, note, floor, why


MODELS = {"gemm": gemm, "fused_moe": fused_moe, "fp8_paged_mqa_logits": paged_logits}


def generic(contract, point, sizes, request):
    return 0.0, sum(sizes.values()), "generic: every tensor's bytes once, no compute term, not probed", None, None


def bounds(schema_path: Path) -> list[dict]:
    """One row per workload of the schema: the bytes, the two terms of the bound and the bound, microseconds."""
    try:
        import aklr  # noqa: F401
    except ModuleNotFoundError:  # not installed: the checkout this book is kept in
        root = next((str(folder) for folder in Path(__file__).resolve().parents
                     if (folder / "aklr" / "plugins").is_dir()), None)
        if root is None:
            raise
        sys.path.insert(0, root)
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.stages._bench._evaluation._request import TrialRequest

    registry = ContractRegistry.default()
    text = schema_path.read_text()
    schema = registry.parse_schema(text.encode(), str(schema_path))
    contract = registry.get(schema.contract_id)
    model = MODELS.get(schema.contract_id.split("@")[0], generic)
    rows = []
    for workload in schema.workloads:
        request = TrialRequest.of_workload(str(schema_path), schema, contract, workload, thresholds={}, incumbent=None)
        sizes = tensor_bytes(contract, request.point)
        compute_seconds, byte_count, note, floor, why = model(contract, request.point, sizes, request)
        compute, read = compute_seconds * 1e6, byte_count / HBM_READ * 1e6
        formula = max(compute, read)
        rows.append({
            "workload": ",".join(f"{name}={value}" for name, value in workload.axes.items()),
            "op": schema.contract_id.split("@")[0], "axes": dict(request.point.axes), "bytes": int(byte_count),
            "compute_us": compute, "read_us": read, "formula_us": formula,
            "floor_us": floor if floor is not None else max(formula, KERNEL_US),
            "floor_is": "measured law" if floor is not None else "formula, not probed",
            "set_by": why or ("compute" if compute >= read else "bytes"), "model": model.__name__,
            "bytes_counted": note,
        })
    return rows


def load_times(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """(kernel, baseline) microseconds by workload from a times file or a KernelForge run_state.json."""
    raw = json.loads(path.read_text())
    if "best_case_times" in raw:
        return ({k: v * 1e3 for k, v in raw["best_case_times"].items()},
                {k: v * 1e3 for k, v in raw.get("baseline_case_times", {}).items()})
    return {k: v * 1e3 for k, v in raw.items()}, {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("schema", type=Path)
    parser.add_argument("--times", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = bounds(args.schema)
    kernel, baseline = load_times(args.times) if args.times else ({}, {})
    for row in rows:
        for label, times in (("kernel", kernel), ("baseline", baseline)):
            if row["workload"] in times:
                row[f"{label}_us"] = times[row["workload"]]
                row[f"{label}_attainment"] = row["floor_us"] / times[row["workload"]]
    if args.json:
        for row in rows:
            print(json.dumps(row))
        return 0
    short = [row["workload"].split(",")[0] for row in rows]
    width = max(len(name) for name in short)
    head = f"{'workload':>{width}} {'MB':>9} {'formula':>8} {'floor':>8}  set by"
    if kernel:
        head = (f"{'workload':>{width}} {'MB':>9} {'formula':>8} {'floor':>8} {'baseline':>9} {'kernel':>9}  "
                "attainment: baseline, kernel | the floor is set by")
    print(f"{rows[0]['op']}: microseconds on AKLR's timer; formula = max(flops at the MFMA peak, bytes at "
          f"{HBM_READ / 1e12:g} TB/s); floor = {rows[0]['floor_is']}")
    print(head)
    for name, row in zip(short, rows, strict=True):
        text = f"{name:>{width}} {row['bytes'] / 1e6:>9.2f} {row['formula_us']:>8.2f} {row['floor_us']:>8.2f}"
        if "kernel_us" in row:
            base = f"{row['baseline_us']:>9.2f}" if "baseline_us" in row else f"{'':>9}"
            base_att = f"{100 * row['baseline_attainment']:.0f}%" if "baseline_us" in row else "-"
            text += f" {base} {row['kernel_us']:>9.2f}  {base_att}, {100 * row['kernel_attainment']:.0f}% |"
        print(f"{text}  {row['set_by']}")
    print(f"bytes counted: {rows[-1]['bytes_counted']} [{rows[0]['model']}]")
    print(f"one more launch in the call adds {EXTRA_LAUNCH_US} us on this timer "
          "(0-2 us on a replayed graph's wall clock)")
    if kernel and all("kernel_us" in row and "baseline_us" in row for row in rows):
        at_floor = sum(row["baseline_us"] / row["floor_us"] for row in rows) / len(rows)
        now = sum(row["baseline_us"] / row["kernel_us"] for row in rows) / len(rows)
        print(f"mean speedup over the baseline: {now:.3f} now, {at_floor:.2f} at the floor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
