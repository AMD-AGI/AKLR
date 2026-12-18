# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The hot kernels of a census tied to the ops that launched them, from a shape pass's traces.

A shape pass serves the same recipe at the same concurrency without CUDA graphs, its profiler windows recording each
CPU op's input dims (record_shapes) and, in some windows, the Python stack (with_stack); its times are no number. In
one rank's trace a kernel is tied to the runtime call that launched it (args.correlation), that call to the CPU op it
ran in (args "External id": the op's "Input Dims" and "Input type"), to the Python frames around it on its thread
(the call site) and to the step span it fell in (stage, batch, phase as the census assigns them). A census kernel is
matched by its exact name in the census's phase; one the shape pass never launched there has no shape.
"""

from __future__ import annotations

import bisect
import json
import re
from collections import Counter, defaultdict

from . import trace as census_trace

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
FRAME_KEEP = re.compile(r"(sglang|aiter|triton_kernels|vllm)/")  # call-site frames worth naming
FRAME_SKIP = re.compile(r"(torch/|triton/runtime|threading\.py|contextlib\.py|<built-in|\bjit\.py)")
OWN_FRAME = re.compile(
    r"sglang/srt/|vllm/(model_executor|v1)/"
)  # the framework's own: preferred as the call site


def sweep(items: list, queries: list) -> dict:
    """For each (t, i) of `queries`, the items of one thread whose interval holds t, outermost first. The items
    (start, end, ...) nest and are sorted by start: a stack holds the open ones (one pass, not a scan per query: an
    eager window holds hundreds of thousands of Python frames)."""
    out, stack, j = {}, [], 0
    for t, i in sorted(queries):
        while j < len(items) and items[j][0] <= t:
            while stack and stack[-1][1] < items[j][0]:
                stack.pop()
            stack.append(items[j])
            j += 1
        while stack and stack[-1][1] < t:
            stack.pop()
        out[i] = [x for x in stack if x[1] >= t]
    return out


def launches(events: list[dict]) -> dict[str, list[dict]]:
    """One rank's trace -> kernel name -> its launches: phase, stage, batch, op, input dims and types, call site."""
    runtime = {}  # correlation -> (pid, tid, ts, external id)
    ops_by_ext = {}  # external id -> the innermost cpu_op of that id
    frames, ops, spans = defaultdict(list), defaultdict(list), defaultdict(list)
    gpu = []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat, args, key = e.get("cat", ""), e.get("args") or {}, (e.get("pid"), e.get("tid"))
        ts = float(e.get("ts", 0))
        end = ts + float(e.get("dur", 0))
        if cat == "cuda_runtime" and "correlation" in args:
            runtime[args["correlation"]] = (*key, ts, args.get("External id"))
        elif cat == "cpu_op":
            ext = args.get("External id")
            if ext is not None and (ext not in ops_by_ext or e.get("dur", 0) < ops_by_ext[ext].get("dur", 0)):
                ops_by_ext[ext] = e
            ops[key].append((ts, end, e))
        elif cat == "python_function":
            frames[key].append((ts, end, e.get("name", "")))
        elif cat == "user_annotation" and (info := census_trace.parse_step(e.get("name", ""))):
            spans[key].append((ts, end, e.get("name", ""), info))
        elif cat in GPU_CATS:
            gpu.append(e)
    for d in (frames, ops, spans):
        for v in d.values():
            v.sort(key=lambda x: x[0])
    # phases as the census assigns them, over every thread's steps in time order
    order = sorted((s[0], key, i) for key, v in spans.items() for i, s in enumerate(v))
    made = []
    for ts, key, i in order:
        _, end, name, info = spans[key][i]
        made.append(census_trace.Step(index=len(made), name=name, cpu_start=ts, cpu_end=end, **info))
    census_trace.assign_phases(made)
    steps = {k: [None] * len(v) for k, v in spans.items()}
    for (_, key, i), step in zip(order, made):
        steps[key][i] = step
    starts = {k: [s.cpu_start for s in v] for k, v in steps.items()}
    queries = defaultdict(list)
    for i, e in enumerate(gpu):
        r = runtime.get((e.get("args") or {}).get("correlation"))
        if r is not None:
            queries[(r[0], r[1])].append((r[2], i))
    frames_at, ops_at = {}, {}
    for key, qs in queries.items():
        frames_at |= sweep(frames.get(key, []), qs)
        ops_at |= sweep(ops.get(key, []), qs)
    out = defaultdict(list)
    for i, e in enumerate(gpu):
        args = e.get("args") or {}
        x = {
            "grid": args.get("grid"),
            "stage": None,
            "bs": None,
            "phase": None,
            "op": None,
            "dims": None,
            "types": None,
            "site": [],
        }
        r = runtime.get(args.get("correlation"))
        if r is not None:
            si = bisect.bisect_right(starts.get((r[0], r[1]), []), r[2]) - 1
            if si >= 0:
                s = steps[(r[0], r[1])][si]
                x |= {"stage": s.stage, "bs": s.bs, "phase": s.phase}
            op = ops_by_ext.get(r[3])
            if op is None:  # launched outside any op's External id: the innermost op around it, if any
                around = ops_at.get(i, [])
                op = around[-1][2] if around else None
            oa = (op or {}).get("args") or {}
            kept = [
                f[2]
                for f in reversed(frames_at.get(i, []))
                if FRAME_KEEP.search(f[2]) and not FRAME_SKIP.search(f[2])
            ]
            # the framework's own frame first (a library's wrapper says nothing of the caller), then the innermost
            own = [f for f in kept if OWN_FRAME.search(f)][:1]
            x |= {
                "op": (op or {}).get("name"),
                "dims": oa.get("Input Dims"),
                "types": oa.get("Input type"),
                "site": own + [f for f in kept if f not in own][:2],
            }
        out[e.get("name", "")].append(x)
    return out


def groups(xs: list[dict]) -> list[dict]:
    """A kernel's launches grouped by (stage, batch, op, dims, types, grid), most launches first, each with the call
    site most of its launches that a window with stacks recorded show (a window without stacks records none)."""
    by: dict[str, list[dict]] = {}
    for x in xs:
        by.setdefault(
            json.dumps([x["stage"], x["bs"], x["op"], x["dims"], x["types"], x["grid"]]), []
        ).append(x)
    out = []
    for key, ys in sorted(by.items(), key=lambda kv: -len(kv[1])):
        stage, bs, op, dims, types, grid = json.loads(key)
        sites = Counter(y["site"][0] for y in ys if y["site"])
        chains = Counter(" <- ".join(y["site"]) for y in ys if y["site"])
        out.append(
            {
                "launches": len(ys),
                "stage": stage,
                "bs": bs,
                "op": op,
                "dims": dims,
                "types": types,
                "grid": grid,
                "site": sites.most_common(1)[0][0] if sites else None,
                "site_chain": chains.most_common(1)[0][0] if chains else None,
            }
        )
    return out


def hot(census: dict, traces: list[str], cover: float) -> dict[str, list[dict]]:
    """Per phase, the census's kernels by share down to `cover` of the phase, each with its launch groups in that
    phase across `traces` (one trace a window: each profiler session numbers its own ids)."""
    tied = defaultdict(list)
    for path in traces:
        for name, xs in launches(census_trace.load_events(path)).items():
            tied[name].extend(xs)
    out = {}
    for phase in ("decode", "prefill", "mixed"):
        rows = sorted(
            (k for k in census["kernels"] if k["phase"] == phase), key=lambda k: -k["share_of_phase"]
        )
        kept, total = [], 0.0
        for k in rows:
            if total >= cover:
                break
            kept.append(k | {"shapes": groups([x for x in tied.get(k["name"], []) if x["phase"] == phase])})
            total += k["share_of_phase"]
        if kept:
            out[phase] = kept
    return out
