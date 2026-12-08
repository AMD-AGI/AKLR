# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Where kimi_k3_layer_post's launch spends its time, stage by stage, at 5 and at 10 rows.

The kernel's sources keep a timeline build (``K2Build.timeline``): thread 0 of every workgroup stamps the
device clock (s_memrealtime, 10 ns a tick) as it passes each of 18 points and stores the record when the
launch ends. This runs the launch on 8 ranks, one GPU a rank, at Kimi-K3.1's sizes with drawn weights, and
prints, for each point, when the last workgroup passes it and when the median one does, in us since the
launch's first workgroup started: the median over the launches and the ranks. A stage's time is the step
from the point before it on the workgroups that run it; a second table has each band of 16 workgroups' last
at every point (the workgroups' own medians), which is where to read who a point waits for: the launch gives
a stage to a range of workgroups (layer.py's docstring).

    torchrun --nproc_per_node 8 benchmarks/kernels/kimi_k3_layer_post_timeline.py --rows 5 --out /tmp/k2tl
    torchrun --nproc_per_node 8 benchmarks/kernels/kimi_k3_layer_post_timeline.py --rows 10 --out /tmp/k2tl
    torchrun --nproc_per_node 8 benchmarks/kernels/kimi_k3_layer_post_timeline.py --rows 10 --variant h0_8 \\
        --out /tmp/k2tl
    python benchmarks/kernels/kimi_k3_layer_post_timeline.py --report /tmp/k2tl

One (rows, variant) a run, a process a rank. ``--report`` (no GPU) puts the runs of a directory side by side.
The node must be idle: every workgroup of a launch waits on the others, on every card.

What is new in a run is the timeline alone; the rest is validation's code (aklr.core.validation's bench, as
``aklr validate`` runs it on a rank). The operands are drawn and laid out by the committed schema's contract at
the run's rows (``ContractWorkload``: its distributions, vLLM's layout of the experts with its padded scale
columns); the kernel is the schema's as AKLR builds it (``BuiltKernel``), its group set up by the kernel's own
runtime over the default process group. A run first launches that kernel as validation does, through AKLR's
dispatch, then the timeline build once on the same operands, and stops unless every rank's outputs of the two
(out and the stream) agree to 20 dB; it prints how close they are (the committed sources': equal).

A sample is a CUDA graph's replay, as a served step is: the launch of every input set in turn (two sets, so
that a launch's dense weights are not the ones the launch before it left in the caches), back to back, and
the timeline is the last one's. The ranks start a replay at the same instant of the node's clock, and the
launch before the timed one leaves them within a launch's start of each other: its last stage waits on every
rank. ``--eager`` launches one by one instead, where the host's part of a call (some tens of us, different on
every rank) sits between two launches and so in the first stage that waits on the other ranks.

A variant is a scratch build: the committed schema's sources with one thing changed, never written back, in a
package and a FlyDSL cache directory of its own (so that it is never handed the committed kernel's binary).
Each of these puts back what upstream's launch has, so a variant's run times the change the sources made, and
its first launch says whether the change left the output as it was (equal):

    two_shot        the all-reduces two-shot above 8 rows (the sources: above 10)
    oproj_branches  o_proj traced in each of the four branches of the workgroups (the sources: once, ahead)
    h0_8            the shared experts' activation on workgroups 8 .., which are the route's from 9 rows (the
                    sources: 28 ..)
    down_loop       the routed down's batch loop with a select of every INTER word an unpicked token reads and
                    each batch's operands copied around the loop (the sources: layer.OPT_DOWN_LEAN)
    route_ballots   the route's candidates placed by a ballot a slot of 64 experts and ranked lane by lane (the
                    sources: layer.OPT_ROUTE_LEAN, a lane count and a wave scan, ranked from LDS). The route is
                    workgroups 0 .. rows - 1: read its point 10 in the band table's first band

A tile of 10 of the 7168-wide rows in LDS (one pass of the router, the latent down projection and the shared
gate | up over their weights at 10 rows, where 8 rows a tile make two) is no such build: with gemv.XTILE_BYTES
at 144 KB and gemv.tile_rows taking any count that fits, the launch's LDS is 165,904 bytes against the 163,840
of a CU (plan.LDS_BYTES), 2,064 over. It needs 2 KB out of the launch's other LDS first.

``--compile-only`` builds the (rows, variant) for gfx950 on the CPU and launches nothing."""

from __future__ import annotations

import argparse
import functools
import glob
import importlib
import json
import math
import os
import pathlib
import statistics
import sys
import tempfile
import time

# a workgroup's points in the order it passes them, and the stage that ends at each (layer.py)
POINTS = (
    (0, "start"),
    (1, "o_proj; on the attention workgroups the all-reduce of its partials"),
    (2, "the attention workgroups' slices; the early GEMVs (router, latent down, shared gate | up)"),
    (8, "gates"),
    (9, "mix: the MoE's input rows out"),
    (13, "the shared experts' activation"),
    (10, "route"),
    (12, "the latent rows loaded"),
    (11, "the route loaded"),
    (3, "the routed experts' gate | up"),
    (15, "the intermediate loaded"),
    (16, "the routed experts' down"),
    (4, "the shared experts' down"),
    (5, "the latent norm"),
    (6, "the up projection"),
    (7, "the final reduce: end"),
)
_STAMP = "            stamp(on, tls, tid, 1)\n"
_OPROJ = "            stage_oproj(c, bid - O0)\n"
VARIANTS = {
    "base": (),
    "two_shot": (("back.py", "    return s > 10\n", "    return s > 8\n"),),
    "oproj_branches": (
        ("layer.py", "        stage_oproj(c, (bid + (BLOCKS - NA)) % BLOCKS)\n", ""),
        *(
            ("layer.py", f"        if {branch}:\n{_STAMP}", f"        if {branch}:\n{_OPROJ}{_STAMP}")
            for branch in ("is_r", "is_l", "(bid >= O0) & ~is_r & ~is_l")
        ),
        (
            "layer.py",
            "        if bid < NA:\n            if const_expr(key.opt & OPT_PRELOAD):\n",
            "        if bid < NA:\n            stage_oproj(c, bid + BLOCKS - NA)\n"
            "            if const_expr(key.opt & OPT_PRELOAD):\n",
        ),
    ),
    "h0_8": (("layer.py", "H0 = NA // 2\n", "H0 = 8\n"),),
    "down_loop": (("layer.py", "    | OPT_BATCH\n    | OPT_DOWN_LEAN\n", "    | OPT_BATCH\n"),),
    "route_ballots": (
        ("layer.py", "    | OPT_DOWN_LEAN\n    | OPT_ROUTE_LEAN\n)\n", "    | OPT_DOWN_LEAN\n)\n"),
    ),
}
BAND = 16
ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEMAS = "aklr/plugins/vllm/models/kimi_k3/layer_post/impls/flydsl/kimi_k3_layer_post_a16w4_*/*.json"


def schema_at(rows: int):
    """The committed schema (n_blocks 8, no new block) with its workload at ``rows`` rows, in memory: (its
    JSON, the schema as its contract narrows it there). No file is written."""
    sys.path.insert(0, str(ROOT))
    from aklr.core.contract.registry import ContractRegistry

    (path,) = glob.glob(str(ROOT / SCHEMAS))
    data = json.loads(pathlib.Path(path).read_text())
    data["workloads"] = data["workloads"][:1]
    data["workloads"][0]["axes"]["n_tokens"] = rows
    contract = ContractRegistry.default().for_schema_json(data)
    point = contract.point_from_json(data, data["workloads"][0]["axes"])
    return data, contract.narrow(point, workloads=data["workloads"], kernel=data["kernel"])


def variant_kernel(variant: str, data: dict, where: str):
    """The kernel module of a package made of the schema's sources with ``variant``'s changes, in ``where``."""
    name = f"k2_timeline_{variant}"
    directory = pathlib.Path(where) / name
    directory.mkdir(parents=True, exist_ok=True)
    sources = {source["path"]: source["content"] for source in data["kernel"]["sources"]}
    for file, old, new in VARIANTS[variant]:
        if sources[file].count(old) != 1:
            raise SystemExit(f"{variant}: {file} does not hold {old!r} once: the sources moved on")
        sources[file] = sources[file].replace(old, new)
    for file, text in sources.items():
        (directory / file).write_text(text)
    (directory / "__init__.py").touch()
    sys.path.insert(0, where)
    return importlib.import_module(f"{name}.kernel")


def validations(schema, device, rank: int, sets: int):
    """What a validation of ``schema`` has on ``device``: (the kernel as it builds it and launches it through
    AKLR's dispatch, the kernel's package, ``sets`` input sets as it draws them for this rank)."""
    from aklr.core.runtime.builder import BuilderRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    built = BuiltKernel.build(schema, str(device))
    module = BuilderRegistry.get_instance().build(schema).metadata.misc["module_name"]
    workload = ContractWorkload.of(schema, schema.workloads[0].axes)
    return built, module.rpartition(".")[0], [workload.draw(f"trial {i}", device, rank) for i in range(sets)]


def launched(torch, built, schema, inputs: list[dict]):
    """Validation's launch of the first input set, through AKLR's dispatch, and what the timeline's launches
    need of it: (the tensors it wrote by name, copied; the call validation assembles of every set, with a
    tensor for each output it leaves to the dispatch; each call's written tensors as before a launch). The
    calls are assembled before the launch, and their written inputs put back after it: validation's launch
    may have written the drawn tensors themselves."""
    axes = schema.workloads[0].axes
    calls = [dict(built.call(drawn, axes)) for drawn in inputs]
    before = [
        {name: call[name].clone() for name in built.dispatcher.contract.mutable_inputs} for call in calls
    ]
    wrote = {name: tensor.clone() for name, tensor in built.bind(inputs[0], axes)().items()}
    for call, kept in zip(calls, before, strict=True):
        for name, tensor in wrote.items():
            if name in kept:
                call[name].copy_(kept[name])
            else:
                call[name] = torch.zeros_like(tensor)
                kept[name] = call[name].clone()
    return wrote, calls, before


def sqnr_db(ours, theirs) -> float:
    """How close ``ours`` is to ``theirs``, in dB, summed in float64: inf where the two are the same, -inf where
    either holds a value that is not finite (no launch's output does)."""
    ours, theirs = ours.double(), theirs.double()
    if not (bool(ours.isfinite().all()) and bool(theirs.isfinite().all())):
        return float("-inf")
    error = float((ours - theirs).square().sum())
    if error == 0.0:
        return float("inf")
    signal = float(theirs.square().sum())
    return 10.0 * math.log10(signal / error) if signal > 0.0 else float("-inf")


def by_workgroup(record) -> dict[int, list]:
    """A launch's record ([workgroups][points] ticks, 0 where a workgroup passes no such point): by point, when
    each workgroup passed it, us since the first workgroup's start (None: it does not)."""
    start = min(row[0] for row in record if row[0] > 0)
    return {
        point: [(row[point] - start) / 100 if row[point] > 0 else None for row in record]
        for point, _ in POINTS
    }


def summary(at: dict[int, list]) -> dict[int, tuple[float, float]]:
    """``by_workgroup``'s times by point as (when the last workgroup passed it, when the median one did), for the
    points some workgroup passes."""
    out = {}
    for point, times in at.items():
        times = sorted(t for t in times if t is not None)
        if times:
            out[point] = (times[-1], statistics.median(times))
    return out


def passed(record) -> dict[int, tuple[float, float]]:
    """A launch's record by point: (when the last workgroup passed it, when the median one did)."""
    return summary(by_workgroup(record))


def workgroup_medians(seen: list[dict]) -> dict[int, list]:
    """Records of ``by_workgroup``'s kind as one: by point, each workgroup's median over the records in which it
    passes the point (a rank's samples; then the ranks' medians)."""
    out = {}
    for point, _ in POINTS:
        out[point] = [
            statistics.median(times) if (times := [t for t in column if t is not None]) else None
            for column in zip(*(one[point] for one in seen), strict=True)
        ]
    return out


def medians(seen: list[dict]) -> dict[int, list[float]]:
    """Records of ``passed``'s kind as one: by point, the median of each of its two times over the records that
    have the point (a rank's samples; then the ranks' medians)."""
    return {
        point: [statistics.median(one[point][j] for one in seen if point in one) for j in (0, 1)]
        for point, _ in POINTS
        if any(point in one for one in seen)
    }


def table(runs: dict[str, dict]) -> str:
    """The runs side by side: for each point the last workgroup's time and the step from the point before it."""
    names = sorted(runs)
    lines = ["point  " + "".join(f"{name:>24}" for name in names) + "   the stage that ends there"]
    before = dict.fromkeys(names, 0.0)
    for point, what in POINTS:
        cells = []
        for name in names:
            got = runs[name]["points"].get(str(point))
            if got is None:
                cells.append(f"{'-':>24}")
                continue
            cells.append(f"{got[0]:9.2f} ({got[0] - before[name]:+6.2f}) m{got[1]:6.2f}")
            before[name] = got[0]
        lines.append(f"{point:5d}  " + "".join(cells) + f"   {what}")
    lines.append(
        "us since the launch's first workgroup started: the last workgroup's (the step from the point above), "
        "m the median workgroup's; "
        + ", ".join(
            f"{name}: {runs[name]['launches']} launches x {runs[name]['ranks']} ranks" for name in names
        )
    )
    return "\n".join(lines)


def bands(name: str, run: dict) -> str:
    """A run's workgroups in bands of ``BAND``: at each point the last of the band's workgroups that pass it."""
    lines = [f"{name}: the last workgroup of each band of {BAND}, by the band's first workgroup; us"]
    lines.append("point  " + "".join(f"{first:8d}" for first in range(0, len(run["workgroups"]["0"]), BAND)))
    for point, _ in POINTS:
        times = run["workgroups"][str(point)]
        cells = []
        for first in range(0, len(times), BAND):
            band = [t for t in times[first : first + BAND] if t is not None]
            cells.append(f"{max(band):8.2f}" if band else f"{'-':>8}")
        lines.append(f"{point:5d}  " + "".join(cells))
    return "\n".join(lines)


def report(directory: str) -> None:
    runs = {}
    for path in sorted(glob.glob(f"{directory}/k2_timeline_*.json")):
        run = json.loads(pathlib.Path(path).read_text())
        runs[f"{run['rows']} rows, {run['variant']}"] = run
    if not runs:
        raise SystemExit(f"no run in {directory}")
    print(table(runs))
    for name in sorted(runs):
        if "workgroups" in runs[name]:
            print()
            print(bands(name, runs[name]))


def timeline_kernel(torch, variant: str, data: dict, package: str, device):
    """The kernel module the timeline is taken of: AKLR's own build of the schema (``package``) for the committed
    sources, a package of the changed sources for a variant. Its builds are timeline builds from here on, and
    its launches leave their timeline in the record returned with it ([workgroups][points] ticks)."""
    if variant == "base":
        kernel = sys.modules[f"{package}.kernel"]
    else:
        kernel = variant_kernel(variant, data, tempfile.mkdtemp(prefix="k2_timeline_"))
    package = kernel.__name__.rpartition(".")[0]
    layer, plan = sys.modules[f"{package}.layer"], sys.modules[f"{package}.plan"]
    record = torch.zeros(plan.BLOCKS, layer.TL_POINTS, dtype=torch.int64, device=device)
    launch = layer.k2_launch
    kernel.K2Build = functools.partial(layer.K2Build, timeline=True)
    kernel.k2_launch = lambda key, **operands: launch(key, tl=record, **operands)
    return kernel, record


def compile_only(args) -> None:
    """Build the (rows, variant) for gfx950 on the CPU through the run's own steps: nothing is launched."""
    os.environ.update(COMPILE_ONLY="1", FLYDSL_COMPILE_ONLY="1", ARCH="gfx950", FLYDSL_COMPILE_ARCH="gfx950")
    os.environ.update(FLYDSL_GPU_ARCH="gfx950", HIP_VISIBLE_DEVICES="", FLYDSL_RUNTIME_ENABLE_CACHE="0")
    import torch

    class Stream:
        cuda_stream = 0

    class Properties:
        multi_processor_count = 256
        gcnArchName = "gfx950:sramecc+:xnack-"

    torch.cuda.current_stream = lambda *a, **k: Stream()
    torch.cuda.get_device_properties = lambda *a, **k: Properties()
    torch.cuda.current_device = lambda: 0
    torch.cuda.is_current_stream_capturing = lambda: False
    torch._C._cuda_getCurrentRawStream = lambda *a, **k: 0
    data, schema = schema_at(args.rows)
    cpu = torch.device("cpu")

    def group_stub(package: str) -> None:
        runtime = sys.modules[f"{package}.runtime"]
        runtime.GROUPS[cpu] = runtime.LayerGroup(None, 0, 8, torch.zeros(8, dtype=torch.int64), 0)
        runtime.tp_agree = lambda ok, group: ok

    built, package, (drawn,) = validations(schema, cpu, 0, 1)
    group_stub(package)
    started = time.time()
    plain, (call,), _ = launched(torch, built, schema, [drawn])
    kernel, record = timeline_kernel(torch, args.variant, data, package, cpu)
    package = kernel.__name__.rpartition(".")[0]
    if args.variant != "base":
        group_stub(package)
    kernel.run(**call)
    builds = sorted((key.tokens, key.timeline) for key in sys.modules[f"{package}.layer"]._BUILDS)
    print(
        f"compiled {args.rows} rows, {args.variant}: {time.time() - started:.0f} s; a tile of the 7168-wide rows "
        f"holds {min(args.rows, sys.modules[f'{package}.gemv'].tile_rows(7168))} rows; the all-reduce is "
        f"{'two' if sys.modules[f'{package}.back'].two_shot(args.rows) else 'one'}-shot; the package's builds "
        f"(rows, timeline) {builds}; the record {tuple(record.shape)}; the launch writes "
        f"{ {name: tuple(tensor.shape) for name, tensor in plain.items()} }; w2's scales "
        f"{tuple(call['w2_scale'].shape)}"
    )


def run(args) -> None:
    if args.variant != "base":
        cache = pathlib.Path(args.out) / f"flydsl_cache_{args.variant}"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(cache)
    import torch
    import torch.distributed as dist

    # a rank as validation's: its card current, then the default process group (CPU collectives on gloo)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.init()
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    world = dist.get_world_size()
    if world != 8 or dist.get_rank() != rank:
        raise SystemExit(
            f"{world} ranks: the launch is built for 8 on one node (torchrun --nproc_per_node 8)"
        )
    data, schema = schema_at(args.rows)
    built, package, inputs = validations(schema, device, rank, args.sets)
    # validation's launch of the committed kernel on the first set
    plain, calls, before = launched(torch, built, schema, inputs)
    del inputs
    torch.cuda.synchronize()
    dist.barrier()
    kernel, record = timeline_kernel(torch, args.variant, data, package, device)
    package = kernel.__name__.rpartition(".")[0]
    abi = sys.modules[f"{package}.abi"]
    group = sys.modules[f"{package}.runtime"].group_of(device)
    # the timeline build on the same operands: its outputs against validation's launch's
    kernel.run(**calls[0])
    torch.cuda.synchronize()
    close = min(sqnr_db(calls[0][name], plain[name]) for name in plain)
    every = [None] * world
    dist.all_gather_object(every, (close, int(group.health[abi.FAILED])))
    if rank == 0:
        print(
            f"{args.rows} rows, {args.variant}: the timeline build's first launch against validation's launch of "
            f"the committed kernel on the same operands ({', '.join(plain)}), by rank: "
            f"{['equal' if c == math.inf else f'{c:.1f} dB' for c, _ in every]}",
            flush=True,
        )
    if any(failed or not c >= 20.0 for c, failed in every):
        raise SystemExit(
            f"rank {rank}: the timeline build's outputs are not the committed kernel's: no timeline"
        )
    for call in calls[1:]:  # the other sets' weights touched
        kernel.run(**call)
    torch.cuda.synchronize()
    order = calls if len(calls) > 1 else calls * 2

    def sample() -> None:
        # the stream and the output as before a first launch, then the launches back to back: the record is the
        # last one's alone
        for call, kept in zip(calls, before, strict=True):
            for name, tensor in kept.items():
                call[name].copy_(tensor)
        for call in order[:-1]:
            kernel.run(**call)
        record.zero_()
        kernel.run(**order[-1])

    if args.eager:
        replay = sample
    else:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sample()
        replay = graph.replay
    dist.barrier()
    replay()
    torch.cuda.synchronize()
    dist.barrier()
    # every rank starts a sample at the same instant of the node's clock
    first = [time.clock_gettime(time.CLOCK_MONOTONIC) + 0.5 if rank == 0 else 0.0]
    dist.broadcast_object_list(first, src=0)
    seen = []
    for i in range(args.launches):
        at = first[0] + i * args.every
        while time.clock_gettime(time.CLOCK_MONOTONIC) < at:
            pass
        replay()
        torch.cuda.synchronize()
        if int(group.health[abi.FAILED]):
            raise SystemExit(f"rank {rank}: a wait in the launch gave up at sample {i}: the node is not idle")
        seen.append(by_workgroup(record.tolist()))
    every = [None] * world
    dist.all_gather_object(every, (medians([summary(one) for one in seen]), workgroup_medians(seen)))
    if rank == 0:
        result = dict(
            rows=args.rows,
            variant=args.variant,
            launches=args.launches,
            ranks=world,
            points={str(point): times for point, times in medians([one for one, _ in every]).items()},
            workgroups={
                str(point): times for point, times in workgroup_medians([one for _, one in every]).items()
            },
        )
        os.makedirs(args.out, exist_ok=True)
        path = f"{args.out}/k2_timeline_{args.rows}_{args.variant}.json"
        pathlib.Path(path).write_text(json.dumps(result, indent=1))
        print(table({f"{args.rows} rows, {args.variant}": result}))
        print(bands(f"{args.rows} rows, {args.variant}", result))
        print(f"written {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--variant", default="base", choices=sorted(VARIANTS))
    parser.add_argument("--launches", type=int, default=300, help="samples")
    parser.add_argument("--every", type=float, default=0.002, help="seconds between samples")
    parser.add_argument("--eager", action="store_true", help="launch one by one, not in a CUDA graph")
    parser.add_argument("--sets", type=int, default=2, help="input sets to cycle")
    parser.add_argument("--out", default="/tmp/k2_timeline")
    parser.add_argument("--report", metavar="DIR", help="print the runs of DIR side by side and exit")
    parser.add_argument("--compile-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.report:
        report(arguments.report)
    elif arguments.compile_only:
        compile_only(arguments)
    else:
        run(arguments)
