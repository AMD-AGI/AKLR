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

- **formula**: max(flops / an MFMA rate, bytes / peak HBM read rate), for the ops whose flops and bytes this file
  knows how to count. The bytes term is a bound. The compute term is an estimate: it uses the rates of this file
  (1749 TF/s bf16, 3200 TF/s fp8 and fp4), and a register-operand microbenchmark read higher (2447-2468 bf16,
  4899-4949 fp8 `mfma_scaled`, 9382-9591 fp4: triton/gluon/mfma.md), so MFMAs alone can need up to 1.4-1.5x (fp4:
  2.9x) less than the compute term says. At calls of a few microseconds no kernel reaches the formula.
- **measured floor**: what probe kernels that do one part of the call and nothing else read on AKLR's own timer
  (kernel time in a replayed graph, caches flushed before each call, rocprofiler-sdk tracer), fitted over a grid
  of shapes. On that timer a kernel that does nothing reads about 4 us and each further launch adds 3.7 us (on
  the wall clock of a replayed graph the same launch costs 0 to 2 us): a floor on this timer is what a kernel is
  scored against, not what a model step pays. It is the probes' time, not a bound: within about 2 us of the
  timer's cost of one kernel, real kernels have read under it.

The measured floor exists for the ops that were probed: bf16 gemm, fused_moe (fp4 experts, 513 experts, 8-320
tokens) and fp8_paged_mqa_logits (32 heads, batch 1-48). Outside the grid a law was fitted on, the row is marked
`extrapolated` and names the grid; where the law then reads below the formula, the row says so and the truth is
between the two. The other GEMMs (fp8 per-token and block-scaled, MXFP4, bmm) get the formula only, marked `not
probed`. Every other op gets NO floor: the bytes column counts each tensor whole, and a call reads a fraction of a
KV pool or of the experts' weights, so that number is above what delivered kernels take (6-35x at the MLA and
attention shapes delivered) and must not be used as a floor or for attainment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Peaks for the formula, MI355X (gfx950). MFMA on register operands: 1690-1760 TF/s bf16 (the test case probe__gemm_large_m,
# 2026-11-26; a whole GEMM reaches 1476-1512), fp8 3150-3320 TF/s at 12288^3-16384^3 (2026-09-04). HBM read: 6.5-6.9
# TB/s (read-only kernels and the MoE and logits read probes, 2026-11-26).
BF16_FLOPS, FP8_FLOPS, HBM_READ = 1749e12, 3200e12, 6.59e12
# AKLR's timer: an empty kernel, and each further launch in the call (the test case probe__gemm_large_m reads 4.00-4.03 and
# 7.75-7.77 us for one and two kernels; the small-m probes these were first read on have no test case in this tree)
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
    read = 1.20 + megabytes * 1e12 / HBM_READ  # a read probe's fixed cost; no test case in this tree
    large = 1.76 + gigaflops / 1.749  # the test case probe__gemm_large_m
    floor = max(KERNEL_US, read, large)
    return floor, "the timer's cost of one kernel (an estimate)" if floor == KERNEL_US else (
        ("the bytes, read once (an estimate below ~30 MB)" if megabytes < 30 else "the bytes, read once")
        if floor == read
        else "compute"
    )


def moe_floor(megabytes: float) -> tuple[float, str]:
    """fused MoE with fp4 experts: the routed experts' weight bytes at a constant rate; the MFMAs (6% of the read)
    hide under it. Fitted on 8-320 tokens, 513 experts, 284-1717 MB; residuals within 2.7 us."""
    # fitted on the probes of the test case probe__fused_moe_inter512 (that test case has no frozen result yet)
    return max(KERNEL_US, 9.5 + 0.1457 * megabytes), "the routed experts' bytes"


def logits_floor(megabytes_distinct: float, kilo_references: float) -> tuple[float, str]:
    """fp8 paged MQA logits: each distinct page read once, the MFMAs and logit epilogue per page reference partly
    overlapped, the logits stored in the loop. Fitted on batch 1-48, 32 heads, 39-420 MB of distinct pages;
    residuals within 0.7 us, 4% between processes."""
    return (
        max(KERNEL_US, 2.68 + 0.1613 * megabytes_distinct + 0.1172 * kilo_references),
        "distinct pages read once, plus the work per page reference",
    )  # the test case probe__logits_32_heads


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
    flops = 2 * axes["m"] * axes["n"] * axes["k"] * axes.get("batch", 1)
    byte_count = sum(sizes.values())
    note = "each of a, b (with its scales) and out once"
    if point.dtypes["a"] in ("bfloat16", "float16") and "batch" not in axes:
        megabytes, gigaflops = byte_count / 1e6, flops / 1e9
        floor, why = gemm_floor(megabytes, gigaflops)
        outside = ""
        fitted = 2304 <= axes["n"] <= 6144 and 1024 <= axes["k"] <= 1536
        if why == "compute" and not (5 <= gigaflops <= 120 and fitted):
            outside = "the compute law was fitted on 5-120 GFLOP (N 2304-6144, K 1024-1536)"
        elif why.startswith("the bytes") and not 51 * 0.98 <= megabytes <= 110 * 1.02:
            outside = "the read law was fitted on 51-110 MB"
        return flops / BF16_FLOPS, byte_count, note, floor, why, outside
    return (
        flops / _rate(point.dtypes["a"]),
        byte_count,
        note + "; not probed for this op and dtype",
        None,
        None,
        "",
    )


def fused_moe(contract, point, sizes, request):
    axes = point.axes
    routes = axes["n_tokens"] * axes["topk"]
    # Under an expert mask the routes name experts of the whole group and this rank drops the others
    # (aklr/plugins/aiter/provider/fused_moe/contract.py: topk_ids over 0..global_experts-1).
    masked = bool(point.attrs.get("has_expert_mask"))
    group = axes["global_experts"] if masked else axes["n_experts"]
    # expected local experts the routes name: a token's top-k ids are distinct, tokens independent
    experts = axes["n_experts"] * (1 - (1 - axes["topk"] / group) ** axes["n_tokens"])
    local_routes = routes * axes["n_experts"] / group
    share = experts / axes["n_experts"]
    weights = sum(sizes.get(name, 0) for name in ("w1", "w2", "w1_scale", "w2_scale"))
    rest = sum(size for name, size in sizes.items() if name not in ("w1", "w2", "w1_scale", "w2_scale"))
    gate_up = axes.get("gate_up_rows", 2 * axes["inter_dim"])
    flops = 2 * local_routes * (axes["model_dim"] * gate_up + axes["inter_dim"] * axes["model_dim"])
    byte_count = share * weights + rest
    note = (
        f"the weights of the experts the routes name (an expected {experts:.1f} of {axes['n_experts']}), "
        "the rest once"
    )
    if masked:
        note += (
            f"; expert mask: {axes['n_experts']} of {group} experts are local, about {local_routes:.0f} of the "
            f"{routes} routes stay"
        )
    megabytes = byte_count / 1e6
    floor, why = moe_floor(megabytes)
    outside = ""
    if not (8 <= axes["n_tokens"] <= 320 and 284 <= megabytes <= 1717 * 1.01) or masked:
        outside = "the law was fitted on 8-320 tokens, 513 experts without a mask, 284-1717 MB"
    return flops / FP8_FLOPS, byte_count, note, floor, why, outside


def paged_logits(contract, point, sizes, request):
    import torch

    call = request.assemble_call(request.draw("trial 0", "cpu"), "cpu")
    lengths, table = call["context_lens"].long(), call["block_tables"].long()
    page_tokens = call["kv_cache"].shape[1]
    page_bytes = sizes["kv_cache"] // call["kv_cache"].shape[0]
    named = torch.cat([table[i, : math.ceil(int(lengths[i]) / page_tokens)] for i in range(lengths.numel())])
    distinct = int(torch.unique(named).numel())
    tokens = int(lengths.sum())
    flops = 2 * tokens * point.axes["n_heads"] * call["q"].shape[-1]
    rest = sum(size for name, size in sizes.items() if name not in ("kv_cache", "logits")) + tokens * 4
    ratio = named.numel() / distinct
    note = (
        f"each of the {distinct} distinct KV pages once; the requests name {named.numel()} pages, {ratio:.2f} "
        f"references a page (read per request that is {named.numel() * page_bytes / 1e6:.0f} MB, not "
        f"{distinct * page_bytes / 1e6:.0f} MB; at {HBM_READ / 1e12:.2f} TB/s, estimated, the two reads take "
        f"{named.numel() * page_bytes / HBM_READ * 1e6:.1f} and {distinct * page_bytes / HBM_READ * 1e6:.1f} us: "
        f"a kernel that loads a page per reference is measured against the first, attention/split_kv.md §7)"
    )
    megabytes = distinct * page_bytes / 1e6
    floor, why = logits_floor(megabytes, named.numel() / 1e3)
    outside = ""
    if point.axes["n_heads"] != 32 or lengths.numel() > 48 or not 39 <= megabytes <= 420:
        outside = "the law was fitted on 32 heads, batch 1-48, 39-420 MB of distinct pages (it has no term in the heads)"
    return flops / FP8_FLOPS, distinct * page_bytes + rest, note, floor, why, outside


MODELS = {
    "gemm": gemm,
    "gemm_a8w8": gemm,
    "gemm_a8w8_blockwise_scaled": gemm,
    "gemm_a4w4_mxfp4": gemm,
    "bmm": gemm,
    "fused_moe": fused_moe,
    "fp8_paged_mqa_logits": paged_logits,
}


def generic(contract, point, sizes, request):
    """An op this file has no model for: the bytes of every tensor, whole. Not a floor."""
    return (
        0.0,
        sum(sizes.values()),
        "generic: every tensor whole (a KV pool, every expert's weights), no compute term: NOT a floor",
        None,
        None,
        "",
    )


def bounds(schema_path: Path) -> list[dict]:
    """One row per workload of the schema: the bytes, the two terms of the bound and the bound, microseconds."""
    try:
        import aklr  # noqa: F401
    except ModuleNotFoundError:  # not installed: the checkout this book is kept in
        root = next(
            (
                str(folder)
                for folder in Path(__file__).resolve().parents
                if (folder / "aklr" / "plugins").is_dir()
            ),
            None,
        )
        if root is None:
            raise
        sys.path.insert(0, root)
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    registry = ContractRegistry.default()
    text = schema_path.read_text()
    schema = registry.parse_schema(text.encode(), str(schema_path))
    contract = registry.get(schema.contract_id)
    model = MODELS.get(schema.contract_id.split("@")[0], generic)
    rows = []
    for workload in schema.workloads:
        request = ContractWorkload.of(schema, dict(workload.axes))
        sizes = tensor_bytes(contract, request.point)
        compute_seconds, byte_count, note, floor, why, outside = model(
            contract, request.point, sizes, request
        )
        compute, read = compute_seconds * 1e6, byte_count / HBM_READ * 1e6
        formula = max(compute, read)
        if model is generic:
            floor_us, floor_is, set_by = None, "none: this op was not probed", "no floor for this op"
        elif floor is None:
            floor_us, floor_is = max(formula, KERNEL_US), "formula, not probed"
            set_by = (
                "the timer's cost of one kernel (an estimate)"
                if formula < KERNEL_US
                else "compute (an estimate: see the rates)"
                if compute >= read
                else "bytes"
            )
        else:
            floor_us, floor_is, set_by = floor, "measured law", why
            if outside:
                set_by += f"; extrapolated: {outside}"
            if formula > floor * 1.02:
                set_by += (
                    f"; the formula reads higher ({formula:.1f} us, "
                    f"{'compute' if compute >= read else 'bytes'}): the truth is between the two"
                )
        rows.append(
            {
                "workload": ",".join(f"{name}={value}" for name, value in workload.axes.items()),
                "op": schema.contract_id.split("@")[0],
                "axes": dict(request.point.axes),
                "bytes": int(byte_count),
                "compute_us": compute,
                "read_us": read,
                "formula_us": formula,
                "floor_us": floor_us,
                "floor_is": floor_is,
                "set_by": set_by,
                "model": model.__name__,
                "extrapolated": outside,
                "bytes_counted": note,
            }
        )
    return rows


def load_times(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """(kernel, baseline) microseconds by workload from a times file or a KernelForge run_state.json."""
    raw = json.loads(path.read_text())
    if "case_times" in raw:  # a forge run's baseline.json: one kernel's times
        raw = raw["case_times"]
    if "best_case_times" in raw:
        return (
            {k: v * 1e3 for k, v in raw["best_case_times"].items()},
            {k: v * 1e3 for k, v in raw.get("baseline_case_times", {}).items()},
        )
    if not isinstance(raw, dict) or not all(isinstance(value, (int, float)) for value in raw.values()):
        raise SystemExit(
            f"{path}: --times takes a JSON object of workload -> milliseconds (the keys as the floor table's first "
            'column in full, e.g. "m=256"), a forge run\'s baseline.json (case_times), or a run_state.json '
            "(best_case_times, baseline_case_times)"
        )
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
                if row["floor_us"] is not None:
                    row[f"{label}_attainment"] = row["floor_us"] / times[row["workload"]]
    if args.json:
        for row in rows:
            print(json.dumps(row))
        return 0
    parts = [row["workload"].split(",") for row in rows]  # the axes whose value changes between the workloads
    moving = [index for index in range(min(map(len, parts))) if len({part[index] for part in parts}) > 1]
    short = [",".join(part[index] for index in (moving or [0])) for part in parts]
    width = max(len(name) for name in short)
    head = f"{'workload':>{width}} {'MB':>9} {'formula':>8} {'floor':>8}  set by"
    if kernel:
        head = (
            f"{'workload':>{width}} {'MB':>9} {'formula':>8} {'floor':>8} {'baseline':>9} {'kernel':>9}  "
            "attainment: baseline, kernel | the floor is set by"
        )
    no_floor = rows[0]["floor_us"] is None
    timed = any("kernel_us" in row for row in rows)  # times given: every row and its columns stay
    if no_floor:
        print(
            f"{rows[0]['op']}: NO FLOOR for this op (not probed). The MB column counts every tensor once, whole, "
            "and the 'formula' is those bytes at a read rate, in us: above what a kernel takes where a call reads "
            "a fraction of a tensor (as a MoE reads the routed experts' weights, or an attention the KV pages "
            "its requests name), below it where the call "
            "reads the same tensor many times over (a pool every request of a large batch names) or writes most "
            "of its bytes. It is not a target. Judge a kernel against the fastest kernel measured at the shape: "
            "the baseline, the op's other kernels where it has any, and, where you write one, a probe that "
            "only moves the bytes the call touches."
        )
        if not timed:
            head = f"{'workload':>{width}} {'MB':>9} {'formula':>8}"
    else:
        print(
            f"{rows[0]['op']}: microseconds on AKLR's timer; formula = max(flops at this file's MFMA rate, bytes "
            f"at {HBM_READ / 1e12:g} TB/s); floor = "
            + (
                f"the formula, never under the timer's cost of one kernel ({KERNEL_US} us); the op was not probed"
                if rows[0]["floor_is"] == "formula, not probed"
                else rows[0]["floor_is"]
            )
        )
    same_cause = len({row["set_by"].partition("; extrapolated")[0] for row in rows}) == 1 and len(rows) > 3
    if same_cause:
        head = head.replace("  set by", "").replace(" | the floor is set by", "")
    print(head)
    hidden = (
        range(3, len(rows) - 3) if no_floor and not timed and len(rows) > 16 else range(0)
    )  # not a target: its ends say it
    for index, (name, row) in enumerate(zip(short, rows, strict=True)):
        if index in hidden:
            if index == hidden.start:
                print(f"{'...':>{width}} ({len(hidden)} more workloads)")
            continue
        if no_floor and "kernel_us" not in row:
            print(f"{name:>{width}} {row['bytes'] / 1e6:>9.2f} {row['formula_us']:>8.2f}")
            continue
        floor = f"{row['floor_us']:>8.2f}" if row["floor_us"] is not None else f"{'none':>8}"
        text = f"{name:>{width}} {row['bytes'] / 1e6:>9.2f} {row['formula_us']:>8.2f} {floor}"
        if "kernel_us" in row:
            base = f"{row['baseline_us']:>9.2f}" if "baseline_us" in row else f"{'':>9}"
            base_att = f"{100 * row['baseline_attainment']:.0f}%" if "baseline_attainment" in row else "-"
            kernel_att = f"{100 * row['kernel_attainment']:.0f}%" if "kernel_attainment" in row else "-"
            text += f" {base} {row['kernel_us']:>9.2f}  {base_att}, {kernel_att} |"
        cause, _, beyond = row["set_by"].partition("; extrapolated")
        print(text + ("*" if beyond else "") if same_cause else f"{text}{'*' if beyond else ''}  {cause}")
    if same_cause and not no_floor:
        print(f"the floor is set, at every workload, by {rows[0]['set_by'].partition('; extrapolated')[0]}")
    notes = {row["set_by"].partition("; extrapolated")[2] for row in rows} - {""}
    for note in sorted(notes):
        print(f"* extrapolated{note}")
    counted = {row["bytes_counted"] for row in rows}
    print(
        ("bytes counted: " if len(counted) == 1 else f"bytes counted, at the last workload ({short[-1]}): ")
        + f"{rows[-1]['bytes_counted']} [{rows[0]['model']}]"
    )
    if not no_floor:
        print(
            "compute terms use 1749 TF/s (bf16) and 3200 TF/s (fp8, fp4); a register-operand microbenchmark read "
            "2447-2468, 4899-4949 and 9382-9591 (triton/gluon/mfma.md): where compute sets the number it is an "
            "estimate, up to 1.4-1.5x (fp4: 2.9x) above what the MFMAs alone need"
        )
    print(
        f"one more launch in the call adds about 4 us on this timer ({EXTRA_LAUNCH_US} in the probes of roofline.py, "
        "4.04-4.07 per added trivial kernel in triton/tuning.md §1) and 0-2 us on a replayed graph's wall clock"
    )
    if not no_floor and kernel and all("kernel_us" in row and "baseline_us" in row for row in rows):
        at_floor = sum(row["baseline_us"] / row["floor_us"] for row in rows) / len(rows)
        now = sum(row["baseline_us"] / row["kernel_us"] for row in rows) / len(rows)
        print(f"mean speedup over the baseline: {now:.3f} now, {at_floor:.2f} at the floor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
