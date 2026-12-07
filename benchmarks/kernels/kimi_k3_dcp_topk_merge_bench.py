# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_dcp_topk_merge's committed kernel against amd_kernels' dcp8_topk_gather_merge_top2048 (what vLLM's
Kimi-K3.1 image runs), on 8 GPUs, at decode row counts and on score planes shaped like a served step's.

    torchrun --nproc_per_node 8 benchmarks/kernels/kimi_k3_dcp_topk_merge_bench.py --rows 40,80,240 \\
        --dist narrow,randn,short --out /tmp/dcp_merge_bench.json

Where the op has several committed schemas (a kernel and its candidate successor), ``--schema`` names the one to run
by its file's name, and one run a schema on the same node compares them.

A rank's plane of a row holds 2048 candidates. ``narrow`` is a decode step at a context of 8K tokens: about 1.1K
real candidates a rank (``--real``, plus up to ``--real-spread``), their scores in a narrow range (``--low`` to
``--high``, as the indexer's ReLU-weighted logits are), the rest -inf with no local index; ``randn`` is amd_kernels'
own benchmark's (randn * 4, every candidate real); ``short`` a context under 2K tokens (fewer than 2048 real
candidates over the 8 ranks).

For each distribution and row count: both kernels once on the same input sets, eagerly; their outputs against each
other and against the op's reference (indptr exactly, the slots up to its end), by rank; the path each took on every
row: amd_kernels' rounds of exchange (1, 2 or 3; computed from its algorithm on the gathered planes: its cut of each
plane, the highest cut, and whether the 2048th key's 10-bit bin lies above it), ours (the row's path word the kernel
writes: the -inf threshold from the headers, the union of the pushed keys, the whole-plane fallback). Then the time
of a call: a CUDA graph of ``--sets`` calls on distinct input sets back to back, replayed ``--repeats`` times, the
ranks lined up (a barrier, then a device sleep) before each replay; per call the replay's time over its calls, the
slowest rank's, median and best over the replays.

The node must be idle: each kernel's workgroups wait on the other ranks'."""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import pathlib
import statistics
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEMAS = "aklr/plugins/vllm/models/kimi_k3/dcp_topk_merge/impls/flydsl/*/*.json"
WORLD, K, STRIDE, NINF = 8, 2048, 64, 0x007FFFFF
OURS_PATHS = {1: "headers (-inf threshold)", 2: "union of pushed keys", 3: "whole-plane fallback"}


def our_kernel(where: str, schema: str = ""):
    """(kernel, runtime) modules of the committed schema's sources, a package of their own in ``where``; of several
    committed schemas the one whose file is ``schema``.json."""
    committed = sorted(pathlib.Path(p) for p in glob.glob(str(ROOT / SCHEMAS)))
    paths = [p for p in committed if schema in ("", p.stem)]
    if len(paths) != 1:
        raise SystemExit(f"--schema: one of {', '.join(p.stem for p in committed)}")
    data = json.loads(paths[0].read_text())
    directory = pathlib.Path(where) / "dcp_merge_bench_kernel"
    directory.mkdir(parents=True, exist_ok=True)
    for source in data["kernel"]["sources"]:
        (directory / source["path"]).write_text(source["content"])
    (directory / "__init__.py").touch()
    sys.path.insert(0, where)
    return importlib.import_module("dcp_merge_bench_kernel.kernel"), importlib.import_module(
        "dcp_merge_bench_kernel.runtime"
    )


def draw(torch, dist_name: str, rows: int, rank: int, seed: int, args, device):
    """This rank's (scores, local_idx, block_table) of one input set."""
    gen = torch.Generator().manual_seed(seed * 1000 + rank)
    col = torch.arange(K)[None]
    if dist_name == "randn":
        scores = torch.randn(rows, K, generator=gen) * 4
        real = torch.full((rows, 1), K)
    else:
        if dist_name == "narrow":
            real = args.real + torch.randint(0, args.real_spread + 1, (rows, 1), generator=gen)
        else:
            real = torch.randint(0, 2048 // WORLD, (rows, 1), generator=gen)
        scores = args.low + (args.high - args.low) * torch.rand(rows, K, generator=gen)
        scores = torch.where(col < real, scores, float("-inf"))
    tokens = torch.rand(rows, 4 * K, generator=gen).argsort(dim=1)[:, :K].int()
    local = torch.where(col < real, tokens, -1).int()
    table = torch.randint(0, 1 << 16, (rows, -(-4 * K // args.page)), generator=gen, dtype=torch.int32)
    return scores.to(device), local.to(device), table.to(device)


def upstream_rounds(torch, planes) -> int:
    """amd_kernels' exchange rounds on one row (its kernel.py's decisions): planes [8, 2048] of unsigned keys."""
    real = planes > NINF
    bins = (planes >> 22) & 1023
    cuts = []
    for p in range(WORLD):
        hist = torch.bincount(bins[p][real[p]], minlength=1024)
        from_top = hist.flip(0).cumsum(0).flip(0)
        within = (from_top <= 512).nonzero()
        cuts.append(int(within[0]) if len(within) else 1024)
    lob = max(cuts)
    valid_t = int(real.sum())
    valid = int((real & (bins >= lob)).sum())
    if valid_t < K or valid >= K:
        return 1
    hist = torch.bincount(bins[real], minlength=1024)
    from_top = hist.flip(0).cumsum(0).flip(0)
    b = int((from_top >= K).nonzero()[-1])
    return 2 if b >= lob else 3


def ukey(torch, scores):
    bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = (bits ^ torch.where(bits >= 0x80000000, 0x7FFFFFFF, 0)) ^ 0x80000000
    return torch.where((bits & 0x7FFFFFFF) > 0x7F800000, 0, key)


def agree(torch, a, b) -> bool:
    (slots, indptr), (their_slots, their_indptr) = a, b
    if not torch.equal(indptr, their_indptr):
        return False
    total = int(indptr[-1])
    return torch.equal(slots.reshape(-1)[:total], their_slots.reshape(-1)[:total])


def timed(torch, dist, calls, sets: int, repeats: int) -> list[float]:
    """us a call of each replay of a graph of ``calls`` (one per input set), this rank's."""
    for call in calls:  # warm
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for call in calls:
            call()
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda._sleep(2_000_000)  # the host's barrier skew absorbed on the device
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        out.append(start.elapsed_time(end) * 1000 / sets)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rows", default="40,80,240")
    parser.add_argument("--dist", default="narrow,randn,short")
    parser.add_argument(
        "--sets", type=int, default=24, help="input sets a graph, one call each (a step's DSA layers)"
    )
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--real", type=int, default=1024)
    parser.add_argument("--real-spread", type=int, default=160)
    parser.add_argument("--low", type=float, default=10.0)
    parser.add_argument("--high", type=float, default=14.0)
    parser.add_argument(
        "--page", type=int, default=1152, help="KV page size (vLLM's block size; 1152 served)"
    )
    parser.add_argument(
        "--schema", default="", help="the committed schema to run, by its file's name (no .json)"
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist

    from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.reference import KimiK3DcpTopkMergeReference

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    if dist.get_world_size() != WORLD:
        raise SystemExit("8 ranks: torchrun --nproc_per_node 8")
    gloo = dist.new_group(backend="gloo")
    kernel, runtime = our_kernel(tempfile.mkdtemp(prefix="dcp_merge_bench_"), args.schema)
    group = runtime.setup(gloo, rank, WORLD, device)
    if group is None:
        raise SystemExit("the kernel's peer memory could not be set up")
    try:
        from amd_kernels.collectives import topk_gather_merge_common as gm
    except ImportError:
        gm = None
    comm = None
    if gm is not None and gm.topk_gather_merge_comm_unsupported_reason(rank, gloo, device, topk=K) is None:
        comm = gm.topk_gather_merge_comm(rank, gloo, device, topk=K)
        comm.warmup()
    reference = KimiK3DcpTopkMergeReference()
    results = []
    for dist_name in args.dist.split(","):
        for rows in (int(r) for r in args.rows.split(",")):
            inputs = [draw(torch, dist_name, rows, rank, s, args, device) for s in range(args.sets)]
            outs = {
                "ours": [
                    (torch.zeros(rows * K, dtype=torch.int32, device=device),
                     torch.zeros(rows + 1, dtype=torch.int32, device=device)) for _ in inputs
                ],
                "amd_kernels": [
                    (torch.zeros(rows * K, dtype=torch.int32, device=device),
                     torch.zeros(rows + 1, dtype=torch.int32, device=device)) for _ in inputs
                ],
            }  # fmt: skip

            def ours(i, rows=rows, inputs=inputs, outs=outs):
                scores, local, table = inputs[i]
                slots, indptr = outs["ours"][i]
                kernel.run(scores=scores, local_idx=local, block_table=table, page_size=args.page, block_stride=STRIDE,
                           dcp_size=WORLD, slots=slots.view(rows, K), indptr=indptr)  # fmt: skip

            def upstream(i, inputs=inputs, outs=outs):
                scores, local, table = inputs[i]
                slots, indptr = outs["amd_kernels"][i]
                comm(scores, local, table, slots, indptr, args.page, STRIDE)

            # eagerly, once each: outputs and paths
            paths = {"ours": {}, "amd_kernels": {}}
            same, right = True, True
            for i in range(args.sets):
                ours(i)
                torch.cuda.synchronize()
                words = group.state[kernel.PATHS : kernel.PATHS + 2 * rows].view(rows, 2)[:, 0].tolist()
                for w in words:
                    name = OURS_PATHS.get(w, f"word {w}")
                    paths["ours"][name] = paths["ours"].get(name, 0) + 1
                if comm is not None:
                    upstream(i)
                    torch.cuda.synchronize()
                    same &= agree(torch, outs["ours"][i], outs["amd_kernels"][i])
                scores, local, table = inputs[i]
                planes = [torch.empty_like(scores) for _ in range(WORLD)]
                dist.all_gather(planes, scores)
                if rank == 0:
                    keys = torch.stack([ukey(torch, p.cpu()) for p in planes])
                    for r in range(rows):
                        name = f"{upstream_rounds(torch, keys[:, r])} round(s)"
                        paths["amd_kernels"][name] = paths["amd_kernels"].get(name, 0) + 1
                every = [None] * WORLD
                dist.all_gather_object(every, (local.cpu(), table.cpu()))
                calls = [
                    dict(scores=planes[p].cpu(), local_idx=every[p][0], block_table=every[p][1], page_size=args.page,
                         block_stride=STRIDE) for p in range(WORLD)
                ]  # fmt: skip
                want = reference.reference(calls, rank)
                right &= agree(torch, (outs["ours"][i][0].cpu(), outs["ours"][i][1].cpu()),
                               (want["slots"], want["indptr"]))  # fmt: skip
            times = {"ours": timed(torch, dist, [lambda i=i: ours(i) for i in range(args.sets)], args.sets,
                                   args.repeats)}  # fmt: skip
            # after the timed runs too: a wait that gave up there is in the line, and so is the sticky word's
            # shortening of every wait after it
            failed = int(group.health[runtime.FAILED])
            if comm is not None:
                times["amd_kernels"] = timed(
                    torch, dist, [lambda i=i: upstream(i) for i in range(args.sets)], args.sets, args.repeats
                )
            every = [None] * WORLD
            dist.all_gather_object(every, (same, right, failed, times))
            if rank == 0:
                line = {"dist": dist_name, "rows": rows, "paths": paths}
                line["ours_equals_reference"] = [e[1] for e in every]
                line["ours_equals_amd_kernels"] = [e[0] for e in every] if comm is not None else None
                line["ours_wait_gave_up"] = [e[2] for e in every]
                for name in times:
                    slowest = [max(e[3][name][k] for e in every) for k in range(args.repeats)]
                    line[f"{name}_us_median"] = round(statistics.median(slowest), 2)
                    line[f"{name}_us_best"] = round(min(slowest), 2)
                results.append(line)
                print(json.dumps(line), flush=True)
    if rank == 0:
        print(f"{'dist':8} {'rows':>4} {'amd_kernels us':>15} {'ours us':>8} {'speedup':>8}  paths")
        for line in results:
            theirs = line.get("amd_kernels_us_median")
            speedup = f"{theirs / line['ours_us_median']:.2f}" if theirs else "-"
            print(f"{line['dist']:8} {line['rows']:4} {theirs or '-':>15} {line['ours_us_median']:8} {speedup:>8}  "
                  f"amd_kernels {line['paths']['amd_kernels']}, ours {line['paths']['ours']}")  # fmt: skip
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(results, indent=1))
    if comm is not None:
        comm.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
