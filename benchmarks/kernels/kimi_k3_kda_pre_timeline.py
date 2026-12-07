# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Where kimi_k3_kda_pre's launch spends its time, stage by stage, at 5 and at 10 rows.

The kernel's sources keep a timeline build (``KdaPreBuild.timeline``): thread 0 of every workgroup stamps the
device clock (s_memrealtime, 10 ns a tick) as it passes each of 15 points and stores the record when the launch
ends. This runs the launch on one GPU (the launch is one rank's own: nothing crosses the TP group) at Kimi-K3.1's
sizes with drawn weights, and prints, for each point, when the last workgroup passes it and when the median one
does, in us since the launch's first workgroup started: the median over the launches. A stage's time is the step
from the point before it on the workgroups that run it; a second table has each band of 16 workgroups' last at
every point (the workgroups' own medians), which is where to read who a point waits for: the launch gives a stage
to a range of workgroups (kda.py's docstring: the attention-residual read on 0 .. 55, the in-projection on 56 ..
252, two 16-row groups each, the KDA tasks, 96 a request, on 0 ..).

    python benchmarks/kernels/kimi_k3_kda_pre_timeline.py --rows 5 --out /tmp/k1tl
    python benchmarks/kernels/kimi_k3_kda_pre_timeline.py --rows 10 --out /tmp/k1tl
    python benchmarks/kernels/kimi_k3_kda_pre_timeline.py --rows 10 --variant x8 --out /tmp/k1tl
    python benchmarks/kernels/kimi_k3_kda_pre_timeline.py --rows 10 --variant x_first --out /tmp/k1tl
    python benchmarks/kernels/kimi_k3_kda_pre_timeline.py --report /tmp/k1tl

One (rows, variant) a run, on the current GPU (``HIP_VISIBLE_DEVICES`` picks it). ``--report`` (no GPU) puts the
runs of a directory side by side. The GPU must be idle: every workgroup of a launch waits on the others.

What is new in a run is the timeline alone; the rest is validation's code (aklr.core.validation's bench, as
``aklr validate`` runs it). The operands are drawn and laid out by the committed schema's contract at the run's
rows (``ContractWorkload``: its distributions, vLLM's state pool of rows a slot, the slots apart by more than
their rows); the kernel is the schema's (n_blocks 8, no bank write) as AKLR builds it (``BuiltKernel``). A run
first launches that kernel as validation does, through AKLR's dispatch, then the timeline build once on the same
operands, and stops unless its outputs (core, the stream, the state pool's two states, each in its own type)
agree with the first's to 20 dB; it prints how close they are (the committed sources': equal).

A sample is a CUDA graph's replay, as a served step is: the launch of every input set in turn (two sets, so that a
launch's in-projection weights are not the ones the launch before it left in the caches), back to back, and the
timeline is the last one's. ``--eager`` launches one by one instead. After the samples the first set is launched
once more, right after another set's launch, and held to validation's outputs as the first launch was: a launch
must not read what the one before it left in its scratch.

A variant is a scratch build: the committed schema's sources with one thing changed, never written back, in a
package and a FlyDSL cache directory of its own (so that it is never handed the committed kernel's binary). Each
puts back what the sources had before a change, so a variant's run times the change, and its first launch says
whether the change left the output as it was (equal):

    x8      the in-projection's x rows in LDS 8 at a time (the sources: 10). At 10 rows each of a workgroup's two
            16-row groups then runs in two tiles (8 + 2 rows, x loaded from device memory for each), and the
            second group's weights are issued only after the first group's last tile: none of them is in flight
            under the attention-residual stages or under the first group's MFMAs, as they are at 5 rows

    slice_serial  the attention-residual slice (point 1) loads an item after the item before's stores (the
                  sources: every item's loads ahead of the first store). LLVM keeps a load behind an earlier store
                  to a buffer it may alias (the stream, the bank), so the slice waits for every load it issued
                  (vmcnt 0) 16 times at 10 rows, 7 at 5 (the sources: twice). On a card at 10 rows the slice
                  took 7.13 us so and 4.48 with the loads ahead, the launch 35.15 and 32.49

    x_first       every in-projection workgroup reads x from its first chunk on (the sources: each from its own
                  place on, 4 KB on from the workgroup before's, wrapping round), the 197 of them on the same lines
                  at once. On a card at 10 rows x into LDS took 7.30 us so and 5.57 from a place a workgroup, the
                  launch 33.1 and 30.3; at 5 rows the launch 28.06 and 27.87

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

# a workgroup's points in the order it passes them, and the stage that ends at each (kda.py)
POINTS = (
    (0, "start"),
    (1, "slice: the stream + delta stored, each source's partial sums of squares and scores (attention)"),
    (2, "gates: the softmax weights of the workgroup's tokens"),
    (3, "mix: the mixed rows normalized, x stored and its slice flagged"),
    (4, "x loaded into LDS (in-projection workgroups; tiled: x ready)"),
    (5, "the in-projection's first 16-row group"),
    (6, "the in-projection's second 16-row group"),
    (7, "a KDA task's inputs issued (state rows, conv window, f_b rows)"),
    (12, "the convolution entered"),
    (13, "the convolution's projected inputs polled"),
    (14, "the convolution state stored"),
    (8, "the convolution: q, k out, v to LDS"),
    (9, "gates: f_a, beta, q, k polled; decay; l2norm"),
    (10, "the recurrence over the request's tokens, a state stored a token"),
    (11, "the gated output norm: end"),
)
# stage_slice's loads, every item's, ahead of its first store, as the sources have it (the two lines the new loop
# also has changed first): slice_serial undoes it
_SLICE_FIRST = (
    (
        "kda.py",
        '                dl = ld_bf4(a["delta"], t * HIDDEN + col)\n',
        "                dl = held[i][4]\n",
    ),
    (
        "kda.py",
        '        w = ld_bf4(a["ares_nw"], col)\n        q = ld_bf4(a["ares_qk"], col)\n',
        "        w, q = held[i][2], held[i][3]\n",
    ),
    (
        "kda.py",
        """    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        live = (tid + THREADS * i) < n
        row = e // QC  # (token, source)
        t = row // ns
        src = row % ns
        col = c0 + (e % QC) * 4
        is_pre = src == nb
        blk = ld_bf4(
            a["blocks"], t * a["blk_sm"] + fx.min(src, nb - 1) * a["blk_sr"] + col
        )
        pre = ld_bf4(a["prefix"], t * HIDDEN + col)
""",
        """    # every item's loads issued ahead of the first item's stores: LLVM keeps a load behind an earlier store
    # to a buffer it may alias (the prefix, the bank), so an item's loads went out only once the item before
    # had its own back, a memory latency an item
    held = []
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        row = e // QC
        t = row // ns
        src = row % ns
        col = c0 + (e % QC) * 4
        blk = ld_bf4(
            a["blocks"], t * a["blk_sm"] + fx.min(src, nb - 1) * a["blk_sr"] + col
        )
        pre = ld_bf4(a["prefix"], t * HIDDEN + col)
        w = ld_bf4(a["ares_nw"], col)
        q = ld_bf4(a["ares_qk"], col)
        dl = None
        if const_expr(c["delta"] and c.get("delta_lds") is None):
            dl = ld_bf4(a["delta"], t * HIDDEN + col)
        held.append((blk, pre, w, q, dl))
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        live = (tid + THREADS * i) < n
        row = e // QC  # (token, source)
        t = row // ns
        src = row % ns
        col = c0 + (e % QC) * 4
        is_pre = src == nb
        blk, pre = held[i][0], held[i][1]
""",
    ),
)
# each workgroup reads x from its own place on (the same chunks, stored to the same LDS rows), as the sources have
# it: x_first undoes it
_X_ROTATE = (
    (
        "kda.py",
        """    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        v = fx.Vector(
            bo.buffer_load(
                rsrc(c["xbuf"]),
""",
        """    # every workgroup from its own place in x, 4 KB on from the workgroup before's (the same chunks, the
    # same LDS rows): the 197 workgroups' reads of one 143 KB spread over memory's channels, not all of them on
    # the same lines at once
    rot = (c["bid"] * 256) % words
    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1) + rot
        e = (e >= words).select(e - words, e)
        v = fx.Vector(
            bo.buffer_load(
                rsrc(c["xbuf"]),
""",
    ),
)
VARIANTS = {
    "base": (),
    "x8": (("kda.py", "XT = 10  # ", "XT = 8  # "),),
    # the sources' slice put back as it was: an item's loads after the item before's stores
    "slice_serial": tuple((file, new, old) for file, old, new in reversed(_SLICE_FIRST)),
    # every workgroup's x read from x's first chunk on, as the sources had it
    "x_first": tuple((file, new, old) for file, old, new in reversed(_X_ROTATE)),
}
BAND = 16
ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEMAS = "aklr/plugins/vllm/models/kimi_k3/kda_pre/impls/flydsl/kimi_k3_kda_pre_strided_rows_*/*.json"


def schema_at(rows: int):
    """The committed schema (n_blocks 8, no bank write) with its workload of ``rows`` rows alone, in memory: (its
    JSON, the schema as its contract narrows it there). No file is written."""
    sys.path.insert(0, str(ROOT))
    from aklr.core.contract.registry import ContractRegistry

    (path,) = glob.glob(str(ROOT / SCHEMAS))
    data = json.loads(pathlib.Path(path).read_text())
    workloads = [w for w in data["workloads"] if w["axes"]["n_tokens"] == rows]
    if not workloads:
        raise SystemExit(f"{path} holds no workload of {rows} rows")
    data["workloads"] = workloads[:1]
    contract = ContractRegistry.default().for_schema_json(data)
    point = contract.point_from_json(data, data["workloads"][0]["axes"])
    return data, contract.narrow(point, workloads=data["workloads"], kernel=data["kernel"])


def variant_kernel(variant: str, data: dict, where: str):
    """The kernel module of a package made of the schema's sources with ``variant``'s changes, in ``where``."""
    name = f"k1_timeline_{variant}"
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


def validations(schema, device, sets: int):
    """What a validation of ``schema`` has on ``device``: (the kernel as it builds it and launches it through
    AKLR's dispatch, the kernel's package, ``sets`` input sets as it draws them)."""
    from aklr.core.runtime.builder import BuilderRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    built = BuiltKernel.build(schema, str(device))
    module = BuilderRegistry.get_instance().build(schema).metadata.misc["module_name"]
    workload = ContractWorkload.of(schema, schema.workloads[0].axes)
    return built, module.rpartition(".")[0], [workload.draw(f"trial {i}", device, 0) for i in range(sets)]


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


def closeness(ours: dict, theirs: dict) -> dict[str, float]:
    """``sqnr_db`` of each tensor of ``theirs`` (validation's launch's) against ``ours``, each value in its own type
    (the reference's ``typed``): the state pool's convolution inputs (bf16) and recurrent states (float32, two of
    the pool's words a value) apart."""
    from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import KimiK3KdaPreReference

    typed = KimiK3KdaPreReference().typed
    heads = theirs["core"].shape[1] // 128
    mine, wanted = typed({name: ours[name] for name in theirs}, heads), typed(theirs, heads)
    return {
        name if what is None else f"{name} ({what})": sqnr_db(a, b)
        for name in theirs
        for (what, a), (_, b) in zip(mine[name], wanted[name], strict=True)
    }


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
    points some workgroup passes; under "end", when the last workgroup passed its last point."""
    out = {}
    for point, times in at.items():
        times = sorted(t for t in times if t is not None)
        if times:
            out[point] = (times[-1], statistics.median(times))
    rows = [[t for t in row if t is not None] for row in zip(*at.values(), strict=True)]
    ends = [max(row) for row in rows if row]
    out["end"] = (max(ends), statistics.median(ends))
    return out


def workgroup_medians(seen: list[dict]) -> dict[int, list]:
    """Records of ``by_workgroup``'s kind as one: by point, each workgroup's median over the records in which it
    passes the point."""
    out = {}
    for point, _ in POINTS:
        out[point] = [
            statistics.median(times) if (times := [t for t in column if t is not None]) else None
            for column in zip(*(one[point] for one in seen), strict=True)
        ]
    return out


def medians(seen: list[dict]) -> dict:
    """Records of ``summary``'s kind as one: by point, the median of each of its two times over the records that
    have the point."""
    return {
        point: [statistics.median(one[point][j] for one in seen if point in one) for j in (0, 1)]
        for point in (*(p for p, _ in POINTS), "end")
        if any(point in one for one in seen)
    }


def table(runs: dict[str, dict]) -> str:
    """The runs side by side: for each point the last workgroup's time and the step from the point before it."""
    names = sorted(runs, key=lambda name: (runs[name]["rows"], runs[name]["variant"]))
    lines = ["point  " + "".join(f"{name:>24}" for name in names) + "   the stage that ends there"]
    before = dict.fromkeys(names, 0.0)
    for point, what in (*POINTS, ("end", "the launch: the last workgroup's last point")):
        cells = []
        for name in names:
            got = runs[name]["points"].get(str(point))
            if got is None:
                cells.append(f"{'-':>24}")
                continue
            cells.append(f"{got[0]:9.2f} ({got[0] - before[name]:+6.2f}) m{got[1]:6.2f}")
            before[name] = got[0]
        lines.append(f"{point!s:>5}  " + "".join(cells) + f"   {what}")
    lines.append(
        "us since the launch's first workgroup started: the last workgroup's (the step from the point above), "
        "m the median workgroup's; "
        + ", ".join(f"{name}: {runs[name]['launches']} launches" for name in names)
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
    for path in sorted(glob.glob(f"{directory}/k1_timeline_*.json")):
        run = json.loads(pathlib.Path(path).read_text())
        runs[f"{run['rows']} rows, {run['variant']}"] = run
    if not runs:
        raise SystemExit(f"no run in {directory}")
    print(table(runs))
    for name in sorted(runs):
        print()
        print(bands(name, runs[name]))


def timeline_kernel(torch, variant: str, data: dict, package: str, device):
    """The kernel module the timeline is taken of: AKLR's own build of the schema (``package``) for the committed
    sources, a package of the changed sources for a variant. Its builds are timeline builds from here on, and
    its launches leave their timeline in the record returned with it ([workgroups][points] ticks)."""
    if variant == "base":
        kernel = sys.modules[f"{package}.kernel"]
    else:
        kernel = variant_kernel(variant, data, tempfile.mkdtemp(prefix="k1_timeline_"))
    package = kernel.__name__.rpartition(".")[0]
    kda, plan = sys.modules[f"{package}.kda"], sys.modules[f"{package}.plan"]
    record = torch.zeros(plan.BLOCKS, kda.TL_POINTS, dtype=torch.int64, device=device)
    launch = kda.kda_pre
    kernel.KdaPreBuild = functools.partial(kda.KdaPreBuild, timeline=True)
    kernel.kda_pre = lambda key, **operands: launch(key, tl=record, **operands)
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
    built, package, (drawn,) = validations(schema, cpu, 1)
    started = time.time()
    plain, (call,), _ = launched(torch, built, schema, [drawn])
    kernel, record = timeline_kernel(torch, args.variant, data, package, cpu)
    package = kernel.__name__.rpartition(".")[0]
    kernel.run(**call)
    kda = sys.modules[f"{package}.kda"]
    builds = sorted((key.tokens, key.qlen, key.timeline) for key in kda._BUILDS)
    print(
        f"compiled {args.rows} rows, {args.variant}: {time.time() - started:.0f} s; the in-projection's x rows in "
        f"LDS {min(args.rows, kda.XT)} at a time ({len(kda.token_tiles(args.rows, kda.XT))} tile(s) a group); "
        f"the package's builds (rows, rows a request, timeline) {builds}; the record {tuple(record.shape)}; the "
        f"launch writes { {name: tuple(tensor.shape) for name, tensor in plain.items()} }"
    )


def run(args) -> None:
    if args.variant != "base":
        cache = pathlib.Path(args.out) / f"flydsl_cache_{args.variant}"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(cache)
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    data, schema = schema_at(args.rows)
    built, package, inputs = validations(schema, device, args.sets)
    # validation's launch of the committed kernel on the first set
    plain, calls, before = launched(torch, built, schema, inputs)
    del inputs
    torch.cuda.synchronize()
    kernel, record = timeline_kernel(torch, args.variant, data, package, device)
    package = kernel.__name__.rpartition(".")[0]
    abi = sys.modules[f"{package}.abi"]
    state = sys.modules[f"{package}.runtime"].state_of(device)
    # the timeline build on the same operands: its outputs against validation's launch's
    kernel.run(**calls[0])
    torch.cuda.synchronize()
    close = closeness(calls[0], plain)
    print(
        f"{args.rows} rows, {args.variant}: the timeline build's first launch against validation's launch of the "
        "committed kernel on the same operands: "
        + ", ".join(f"{name} {'equal' if c == math.inf else f'{c:.1f} dB'}" for name, c in close.items()),
        flush=True,
    )
    if int(state.health[abi.FAILED]) or not all(c >= 20.0 for c in close.values()):
        raise SystemExit("the timeline build's outputs are not the committed kernel's: no timeline")
    for call in calls[1:]:  # the other sets' weights touched
        kernel.run(**call)
    torch.cuda.synchronize()
    order = calls if len(calls) > 1 else calls * 2

    def sample() -> None:
        # the written inputs and the output as before a first launch, then the launches back to back: the record
        # is the last one's alone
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
    replay()
    torch.cuda.synchronize()
    seen = []
    for i in range(args.launches):
        at = time.monotonic() + args.every
        while time.monotonic() < at:
            pass
        replay()
        torch.cuda.synchronize()
        if int(state.health[abi.FAILED]):
            raise SystemExit(f"a wait in the launch gave up at sample {i}: the GPU is not idle")
        seen.append(by_workgroup(record.tolist()))
    # the first set once more, right after the samples' last launch (another set's): a launch must not read
    # what the one before it left in its scratch
    for name, tensor in before[0].items():
        calls[0][name].copy_(tensor)
    kernel.run(**calls[0])
    torch.cuda.synchronize()
    again = closeness(calls[0], plain)
    print(
        f"the first set again after {args.launches} samples: "
        + ", ".join(f"{name} {'equal' if c == math.inf else f'{c:.1f} dB'}" for name, c in again.items()),
        flush=True,
    )
    if int(state.health[abi.FAILED]) or not all(c >= 20.0 for c in again.values()):
        raise SystemExit("the launch's outputs after the samples are not the committed kernel's: no timeline")
    result = dict(
        rows=args.rows,
        variant=args.variant,
        launches=args.launches,
        points={str(point): times for point, times in medians([summary(one) for one in seen]).items()},
        workgroups={str(point): times for point, times in workgroup_medians(seen).items()},
    )
    os.makedirs(args.out, exist_ok=True)
    path = f"{args.out}/k1_timeline_{args.rows}_{args.variant}.json"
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
    parser.add_argument("--out", default="/tmp/k1_timeline")
    parser.add_argument("--report", metavar="DIR", help="print the runs of DIR side by side and exit")
    parser.add_argument("--compile-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.report:
        report(arguments.report)
    elif arguments.compile_only:
        compile_only(arguments)
    else:
        run(arguments)
