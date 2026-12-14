"""How many kernels one call launches: every AKLR kernel under a directory, and its baseline.

For each schema file (from the checkout's root, in the framework's image, on one GPU) and a few of its workloads
(the smallest, the middle and the largest of those recorded served), the kernel and the op's baseline are each
captured in a CUDA graph under AKLR's own kernel tracer, the way validate times them, and the kernels inside one
call are listed: how many, which, and their traced time. A kernel that takes more than one launch is a candidate
for fusing inside its op; a baseline that takes several is a chain the op already replaces.

One JSON line per (schema, workload). Ops whose bench runs on several ranks are listed as skipped. The traced
times are a guide only when the GPU is shared; the counts are exact.
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback
import uuid
from collections import defaultdict
from pathlib import Path

_ROW_AXES = ("m", "n_tokens", "n_rows", "batch", "n_requests")


def verify_tokens(command: list[str]) -> int:
    """The rows a request's verify reads, from a serving command, as survey.sh reads them: SGLang's
    --speculative-num-draft-tokens, a DSpark block and the token it extends, vLLM's --speculative-config drafts and the
    token they extend; 1 without a speculative config."""
    text = " ".join(command)
    if found := re.search(r"--speculative-num-draft-tokens[ =](\d+)", text):
        return int(found[1])
    if found := re.search(r"--speculative-dspark-block-size[ =](\d+)", text):
        return int(found[1]) + 1
    if found := re.search(r'"num_speculative_tokens": *(\d+)', text):
        return int(found[1]) + 1
    return 1


def _min_speedup() -> float:
    """AKLR's bar for a measured workload: env.AKLR_MIN_SPEEDUP on a tree with main's #508, RuntimeEnv before it."""
    from aklr.core.platform import env

    try:
        return float(env.AKLR_MIN_SPEEDUP)
    except AttributeError:
        return env.RuntimeEnv().min_speedup


def fold(scope: list[tuple[str, float]], replays: int) -> list[tuple[str, float]]:
    """One call's kernels from a profiler scope that lists each replay's kernels one after the other: the names
    of the first replay, each with its mean time over the replays. A scope that is not a whole number of replays
    is returned as it is."""
    n = len(scope) // replays if replays else 0
    if n == 0 or len(scope) % replays:
        return scope
    return [(scope[i][0], sum(scope[r * n + i][1] for r in range(replays)) / replays) for i in range(n)]


def kernels_of_a_call(fn, calls=6, replays=10):
    """[(kernel name, traced us)] of one call of fn in a CUDA graph (the median call by kernel count; the time is
    the mean over the replays)."""
    import torch

    from aklr.core.utils import testing

    testing.kernel_tracer()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
        torch.cuda.synchronize()
        with testing._kernel_bench_session() as (profiler, session):
            graph = torch.cuda.CUDAGraph()
            prefix = f"aklr.{uuid.uuid4().hex}."
            with testing.cuda_graph_without_gc(graph, stream=stream):
                for i in range(calls):
                    testing.flush_l2_cache()
                    with profiler.scope(f"{prefix}{i:08d}"):
                        fn()
            torch.cuda.synchronize()
            try:
                for _ in range(replays):
                    graph.replay()
                torch.cuda.synchronize()
            finally:
                profiler.deactivate(session, flushing=True)
            database = profiler.get_data(session)
            del graph
    scopes = []

    def leaves(node, out):
        children = node.get("children", [])
        if not children:
            out.append(
                (node.get("frame", {}).get("name", "?"), node.get("metrics", {}).get("time (ns)", 0) / 1e3)
            )
        for child in children:
            leaves(child, out)

    def visit(node):
        if node.get("frame", {}).get("name", "").startswith(prefix):
            out = []
            for child in node.get("children", []):
                leaves(child, out)
            scopes.append(out)
            return
        for child in node.get("children", []):
            visit(child)

    for node in database:
        visit(node)
    if not scopes:
        return []
    calls_ = sorted((fold(scope, replays) for scope in scopes), key=len)
    return calls_[len(calls_) // 2]


def run(args) -> int:
    shard, shards = (int(x) for x in args.shard.split("/"))

    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    import torch

    import aklr.core.utils.testing  # noqa: F401 -- loads the kernel tracer: it has to be in before the process's first kernel
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.validation.report import PlatformRecord
    from aklr.core.validation.validators import ValidationScope
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._op_bench import OpBench
    from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
    from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent
    from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
    from aklr.core.validation.validators.bench.validator import BenchValidator

    min_speedup = _min_speedup()
    work = Path(f"/tmp/launch_census_{os.getpid()}")
    work.mkdir(parents=True, exist_ok=True)
    root = Path.cwd()
    unders = [u for u in str(args.under).split(",") if u]
    os.chdir(work)  # the process group's rendezvous file
    BenchValidator._join_process_group()
    os.chdir(root)
    platform = PlatformRecord.current()
    target = DeviceTarget.from_names(platform.arch, platform.hardware)
    plans = [
        plan
        for under in unders
        for plan in SchemaPlan.for_scope(
            ValidationScope.of_working_tree(None, None).under(under), target, min_speedup, timed=False
        )
    ]
    unmeasured: set[str] = set()
    # the rows serving ran, each picked as the listed workload nearest it: a framework swaps a baseline's kernels by
    # rows (vLLM's unquantized GEMM: wvSplitK at 5, Triton's _gemm_a16_w16_kernel at 10-40, hgemm_bf16 from 45), and
    # the smallest, middle and largest of a file (Kimi-K3's kda_core: 5, 45, 80) missed the one c2 and c8 served
    wanted_rows = {int(r) for r in str(getattr(args, "rows", "") or "").split(",") if r.strip()}
    if getattr(args, "recipe", None) and getattr(args, "conc", ""):
        tokens = verify_tokens(json.loads(args.recipe.read_text())["launch"]["command"])
        wanted_rows |= {int(c) * tokens for c in args.conc.split(",") if c.strip()}
        print(
            f"census: rows {sorted(wanted_rows)} ({tokens} a request's verify, from {args.recipe.name})",
            flush=True,
        )
    served_rows: dict[str, set[int]] = defaultdict(set)
    if getattr(args, "served", None):  # the scenarios the server's AKLR lines name
        text = args.served.read_text(errors="replace")
        names = set(re.findall(r"\[aklr op\].*?\bscenario=(\S+)", text))
        for scenario, point in re.findall(r"\[aklr op\].*?\bscenario=(\S+) point=(\S+)", text):
            axes = dict(a.split("=", 1) for a in point.split(",") if "=" in a)
            axis = next((a for a in _ROW_AXES if a in axes), None)
            if axis and axes[axis].isdigit():
                served_rows[scenario].add(int(axes[axis]))
        contracts = set(re.findall(r"\[aklr op\].*?\bcontract=(\S+?)@", text))
        # an op whose committed files carry no measurement declines before naming a scenario (scenario=- reason=
        # not_measured: Kimi-K3 vLLM's kda_core, latent_up_proj): its files, at their listed workloads, or its kernels
        # read as nobody's and gaps took its sites for a new op
        unmeasured = set(
            re.findall(r"\[aklr op\].*?\bcontract=(\S+?)@\S*\s.*?\bscenario=-\s.*?reason=not_measured", text)
        )
        have = {n for n in names if any(f"/{n}/" in str(p.path) for p in plans)}
        # a served scenario with no file still needs its baseline's kernel names (a coverage gap): one other file
        # of its contract stands in, the closest by name (every gemm scenario made it 328 files)
        stand_ins = []
        for missing in sorted(names - have):
            # the contract's file whose scenario shares most words with the missing one (its dtype, activation,
            # layout): a stand-in of another dtype runs another baseline kernel (DeepSeek-V4.1's fused_moe stage 2)
            words = set(missing.split("_"))
            candidates = [
                p for p in plans if any(missing.startswith(c) for c in contracts if f"/{c}_" in str(p.path))
            ]
            if candidates:
                pick = max(candidates, key=lambda p: len(words & set(Path(p.path).parent.name.split("_"))))
                stand_ins.append(re.escape(str(pick.path)))
        args.scenario = (
            "|".join(
                [f"/{re.escape(n)}/" for n in sorted(have)]
                + stand_ins
                + [f"/{re.escape(c)}_[^/]*/" for c in sorted(unmeasured)]
            )
            or "^$"
        )
        print(f"{len(names)} scenarios the server ran: {', '.join(sorted(names))[:300]}", flush=True)
        if not names:  # an empty census says nothing by itself: say why
            from .served import diagnose, provider_importable

            for line in diagnose(text.splitlines(), provider_importable()):
                print(line, flush=True)
    if getattr(
        args, "scenario", ""
    ):  # the served model's scenarios only: a directory holds other models' too
        wanted = re.compile(args.scenario)
        plans = [plan for plan in plans if wanted.search(str(plan.path))]
    plans = [plan for i, plan in enumerate(plans) if i % shards == shard]
    device = torch.device("cuda", torch.cuda.current_device())
    profile = MeasurementProfile(num_trials=1)
    print(
        f"{len(plans)} schemas under {args.under} (shard {args.shard}) on {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    def write(row):
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")

    write({"census_begun": len(plans), "under": unders, "shard": args.shard})

    def progress(n, plan, what):
        """A line for every file, a skipped one too (a Kimi-K3 vLLM census numbered 338 of 353: its 15 skips printed none)."""
        print(f"[{n + 1}/{len(plans)}] {plan.path} {what}", flush=True)

    for n, plan in enumerate(plans):
        base = {"schema": plan.path}
        if plan.schema is None or plan.skipped is not None or plan.findings:
            why = plan.skipped or "; ".join(f.detail for f in plan.findings) or "unparsed"
            write(base | {"skipped": why})
            progress(n, plan, f"skipped: {why[:120]}")
            continue
        schema = plan.schema
        served = sorted(
            (w for w in schema.workloads if w.accuracy == "passed" and (w.speedup or 0) >= min_speedup),
            key=lambda w: sorted(w.axes.items()),
        )
        listed_only = not served and schema.contract_id.split("@")[0] in unmeasured
        if listed_only:  # no measurement yet: its listed workloads, which serve once CI measures them
            served = sorted(schema.workloads, key=lambda w: sorted(w.axes.items()))
        base |= {
            "contract": schema.contract_id,
            "scenario": schema.name,
            "backend": str(getattr(schema.kernel.language, "value", schema.kernel.language)),
            "served": len(served),
            "workloads": len(schema.workloads),
        } | ({"unmeasured": True} if listed_only else {})
        if not served:
            write(base | {"skipped": "no served workload"})
            progress(n, plan, "skipped: no served workload")
            continue
        picks = {0, len(served) // 2, len(served) - 1} if args.points >= 3 else {0}
        axis = next((a for a in _ROW_AXES if a in served[0].axes), None)
        for r in sorted(wanted_rows | served_rows.get(schema.name, set())) if axis else ():
            picks.add(min(range(len(served)), key=lambda i: abs(int(served[i].axes[axis]) - r)))
        points = [(dict(served[i].axes), served[i]) for i in sorted(picks)]
        # a --rows count no listed workload has: the nearest one's axes at that count, a stand-in, so that what the
        # framework launches for the op's call there is known (MiniMax-M3.1's fused_moe lists up to 16 rows; the
        # decode serves 64 and 128 past its route, which only the baseline there shows: gaps' off-path check)
        have = {int(a[axis]) for a, _ in points} if axis else set()
        for r in sorted(wanted_rows - have) if axis else ():
            near = min(served, key=lambda w: abs(int(w.axes[axis]) - r))
            points.append((dict(near.axes) | {axis: r}, None))
        t0 = time.monotonic()
        try:
            bench_type = OpBench.for_op(schema.op_type)
            if bench_type.ranks(schema) > 1:
                write(base | {"skipped": f"{bench_type.ranks(schema)} ranks"})
                progress(n, plan, f"skipped: {bench_type.ranks(schema)} ranks")
                continue
            with torch.no_grad():
                bench_type.setup(schema)
                try:
                    candidate = BuiltKernel.build(schema, device)
                    bench = bench_type(plan.path, candidate, profile, device)
                    baseline_type = type(candidate.dispatcher.contract.baseline)
                    opponent = BaselineOpponent(f"{baseline_type.__module__}.{baseline_type.__qualname__}")
                    for axes, workload in points:
                        row = (
                            base
                            | {"axes": axes}
                            | (
                                {"speedup": workload.speedup, "microseconds": workload.microseconds}
                                if workload is not None
                                else {
                                    "stand_in": True
                                }  # no listed workload: the baseline's kernels are the point
                            )
                        )
                        try:
                            from aklr.core.validation.validators.bench._plan._plan import WorkloadPlan
                            from aklr.core.validation.validators.bench._plan._threshold import Threshold
                            from aklr.core.validation.validators.workload_key import WorkloadKey

                            key = WorkloadKey(axes=axes)
                            wplan = WorkloadPlan(key=key, opponent=opponent, threshold=Threshold.RETAIN)
                            inputs = next(iter(bench.trials(wplan)))
                            for side in ("kernel", "baseline"):
                                try:
                                    kernels = kernels_of_a_call(
                                        candidate.bind(inputs, key.axes)
                                        if side == "kernel"
                                        else opponent.bind(bench, inputs, key)
                                    )
                                except Exception as error:  # noqa: BLE001 -- a stand-in's kernel may not take it
                                    if workload is not None:
                                        raise
                                    row[f"{side}_error"] = f"{type(error).__name__}: {str(error)[:200]}"
                                    continue
                                row[side] = {
                                    "launches": len(kernels),
                                    "us": round(sum(us for _, us in kernels), 3),
                                    "kernels": [[name[:80], round(us, 3)] for name, us in kernels],
                                }
                        except Exception as error:  # noqa: BLE001 -- one workload's failure is a row, not the end
                            row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
                        write(row)
                    del bench, candidate
                finally:
                    bench_type.teardown(schema)
        except Exception as error:  # noqa: BLE001
            write(
                base
                | {
                    "error": f"{type(error).__name__}: {str(error)[:300]}",
                    "trace": traceback.format_exc()[-600:],
                }
            )
        torch.cuda.empty_cache()
        progress(n, plan, f"{time.monotonic() - t0:.0f} s")
    write(
        {
            "census_done": len(plans),
            "under": unders,
            "shard": args.shard,
            "scenario": getattr(args, "scenario", ""),
        }
    )
    print("CENSUS_DONE", flush=True)
    return 0
