"""Check a new kernel for an existing AKLR op against the op's reference, its baseline and the kernel it would
replace: is it right, how many kernels does one call launch, and how long does a call take on two clocks.

--schema is a committed kernel of the scenario (the incumbent), or a schema file without a kernel (a new op's
exported scenario: then there is no incumbent); --kernel DIR holds the candidate's kernel.py (entry `run`, AKLR's
kernel rules) and any sibling .py files; --kernel DIR,DIR,... times several variants side by side (named c:<dir>), one
that does not build left out. Without --kernel only the incumbent and the baseline are measured. For each value of the var axis:
  right      the contract's own check of the outputs against its reference (per trial)
  launches   kernels inside one call, under AKLR's kernel tracer in a CUDA graph
  validate   microseconds per call on validate's clock (aklr.core.utils.testing.bench_cudagraph: the kernels'
             traced times, a 1 GiB read before each call flushing the L2 and the MALL, captured in its graph;
             each launch reads about 4 us at least). The data caches are cold, but every call reads the same
             tensors at the same addresses.
  replay     microseconds per call as 32 calls back to back in a CUDA graph replay (what serving pays per call
             when the caches are warm; a launch costs about 1.6 us)
--cold [K] times both clocks on copies of the read-only inputs (the contract's inputs no kernel writes) of
--cold-min-mb (16) or more, each call on the next copy in turn: in validate's graph (its flushes kept) and in the
replay's, whose calls are whole rounds of the copies, so that two calls in a row never read the same copy. K x a
copy's bytes passes twice the caches (the MALL and every XCD's L2, hardware.json by the device's architecture) and
--cold-span-gb of addresses (8: a model's other layers' weights between two calls of one in serving, which a flush
of the same 1 GiB does not stand for), K is at least 2, `--cold K` sets it, and every contender's copies fit in half
the card's free memory or K is cut (said). Each contender's line then adds TB/s, a copy's bytes over its time on
the two clocks: an upper bound where a call reads part of them (a MoE reads its routed experts alone); --json
records K, the copied inputs and both. MiniMax-M3.1's routed experts at 128 rows read 80 us on validate's clock and
125 us served (124.4 us of the kernels' own time, no gap, no overlap in the trace), a dense prefill MoE reading its
whole 2 GB at once the same on both: a cold clock is calibrated against a served trace before its numbers count.
A contender that runs out of memory is not measured (UNMEASURED), not wrong: it decides no row; a candidate's rows
so ended close the run with OPCHECK_UNMEASURED (exit 2), not OPCHECK_FAILED (exit 1).
A fused kernel should be right, launch fewer kernels, and win on both clocks.

Each contender's accuracy is read in two columns, the worst of its trials a tensor, the lines as the forge driver's:
against the contract's reference, `accuracy: <row> <contender> <tensor> err X / bound Y / margin Z (<measure>)`, and,
where the op's baseline is the framework's own call for the stretch (its class's `framework_call = True`, what
`scaffold` writes; `--against-baseline` for another), against it on the same inputs by the contract's bounds and
check, `baseline_accuracy: ...` (the baseline's own line is against the reference). The table gives each column's
least margin (`ref margin`, `base margin`) and the worst slice against the reference (`worst slice`: each bounded
tensor read row by row and by a row's heads, as the forge driver reads it, `margin@[index]`; a candidate's slice past
the bound is wrong, `slice_mismatch:`, where the whole passes); --json records both, `against_reference` and
`against_baseline`, for every contender. Validate checks a kernel against the reference alone, which a misreading of serving's path (a scale,
a normalization, a padding) shares with the kernel; a contender past its bounds against the framework is wrong (exit
1), a baseline that cannot run says why. With the starting kernel's margins (a forge run's start_accuracy.json:
--start-accuracy, else one in the working directory, beside --schema or beside a --kernel directory), a contender's
margin against the reference under half the start's is named, as the forge driver names it: `accuracy_margin: <row>
<contender> <tensor> shrank from A to B` (a warning, the verdict unchanged).

--also FILE[,FILE...] adds other committed kernels of the same scenario as contenders (named by their file's first
eight characters), each at every requested value within the rows its file lists (a kernel past them can fault the
GPU: Kimi-K3's MLA file of batch 1-2 at 48; such a row reads UNMEASURED, `--past-range` runs it anyway): a kernel
listed for other rows is often right at a row nothing is listed for.

`--also all` takes every kernel file of the scenario, in every language the image can build, that lists a row
within four times the largest requested (built, and timed within its own rows), and
the run ends with what the workload lists miss at the rows timed (a row past every file's own is named apart): rows nothing is listed for where a committed kernel is right and
1.05 times the baseline, and rows whose listed kernel another committed kernel beats by 5% in a replay without
losing on validate's clock.
--stress N stresses the incumbent and each --kernel directory (not --also's files, right or not), at each row, on two fresh input sets: N eager calls
alternating the sets with torch.empty prefilled with random bytes, 100 CUDA graph replays, 20 calls each on streams
limited to 16 and to 64 CUs, and 50 pairs on two streams at once; every output bitwise against its set's first
call, and a call that differs checked against the contract (a kernel with a hand-off between workgroups, a split
fold or tags in scratch has to pass it; a hang shows as the lock's timeout). A candidate whose bits differ at a row
where the incumbent's held fails too, within the contract or not, and where the incumbent's differ too (an atomic
sum), one whose worst row is 3 dB further from its first call than the incumbent's: hold a forge's pick to its start
with --schema the start's file. Run it in a process of its own.
--json FILE appends one record per row and contender (`fuse_kernel listing FILE...` prints the same summary over
several runs). --rows takes ranges: 1-16,24,32.

--repeat N reads both clocks N times, every contender in turn, each pass in another order (clock_order), prints
the means and how often the candidate was the lower of the pair: a margin smaller than the spread between readings
is not a result (a one-launch MoE kernel led its incumbent by 0.1-0.25 us with 0.3 us between readings). A
contender read later in a pass reads slower (two builds of one MoE config 3-5% apart): a sweep of several
candidates takes --repeat at least the contenders' count, and two builds of one config among them for the spread.
Compare numbers of this tool with each other only: its replay clock has read up to 1 us below a hand-written replay
loop of the same kernel. A row whose
incumbent reads more than a quarter off its stored microseconds is flagged: another load on the GPU, or another
image than the one the file was measured in.

--beside MODULE:FUNCTION (or FILE.py:FUNCTION) adds a third clock, the concurrent one, for a width the framework runs
beside another stream's work (vLLM 0.35's MiniMax-M3.1 decode: the shared expert's GEMMs on a side stream up to 64
rows). FUNCTION takes a row's axes and the device, builds its own inputs at that width and returns a closure that
launches that work once (None where nothing runs beside the op at the row). A contender's call goes into a CUDA graph
in the framework's order: an event recorded on the main stream, the companion on a side stream after it, the call on
the main stream, the side stream's end waited, the companion's output added to the call's output of its shape (vLLM's
`routed + sh`). The graph is replayed after validate's 1 GiB flush, each call on the next --cold copy, every
contender read in the passes and the order of the other clocks, beside one companion a row. `segment` is the fork to
the add's end (timing events either side of the replay, the median), `op` the call's kernels' own traced time beside
the companion (the mean: what a served profiler reads of them), the companion's and the add's beside it; a contender's
line sets its two ratios to the baseline next to its ratio on validate's clock. MiniMax-M3.1's MoE op at 64 rows read
83 us on validate's clock against vLLM's 90, and 110 us served beside the shared expert against vLLM's 94: such a width
is decided on this clock, or in serving, not on a clock that has the GPU to itself. --beside-baseline-only puts the
companion beside the baseline's call alone, every other contender's call alone in the same graph and flushes: a fused
op that runs that work itself (the shared expert in its launches) against the baseline's segment beside it.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from . import records


@functools.cache
def source_digest() -> str:
    """This opcheck's own digest, the sha256 of opcheck.py cut to 12 hex digits: every run writes it in its first
    record, so a reader of the records (skeleton check) can tell they come from the opcheck it ships with."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def begun_record(schema) -> dict:
    """A run's first --json record: settle reads each run's dead contender apart from the next run's, and the
    opcheck that wrote the run."""
    return {"opcheck_begun": str(schema), "opcheck": source_digest()}


def stress_banner() -> str:
    """A stress run's first printed line: the opcheck that ran it, for a reader of its printed output."""
    return f"stress: opcheck {source_digest()}"


def replay_us(fn, calls=32, replays=200, budget_s=2.0, least=1):
    """Microseconds per call as `calls` calls back to back in a CUDA graph replay, the best of five readings. A
    heavy call gets fewer calls a graph and fewer replays a reading, so that the whole measurement stays near
    `budget_s`; never fewer than `least` calls a graph."""
    import torch

    try:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        one = max(time.perf_counter() - t0, 1e-7)  # eager, host time included: an upper bound
        calls = max(least, min(calls, int(0.02 / one)))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(calls):
                fn()
        graph.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        replays = max(3, min(replays, int(budget_s / 6 / max(time.perf_counter() - t0, 1e-7))))
        for _ in range(min(10, replays)):
            graph.replay()
        torch.cuda.synchronize()
        best = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(replays):
                graph.replay()
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t0) / replays / calls * 1e6)
        return best
    except Exception as error:  # noqa: BLE001 -- a call that cannot be captured has no replay time
        print(f"    (no replay time: {type(error).__name__}: {str(error)[:120]})")
        return float("nan")


HARDWARE = Path(__file__).with_name("hardware.json")


def cache_bytes(props) -> int:
    """The bytes of the caches a cold call has to find its inputs outside of: the MALL and every XCD's L2, by the
    device's architecture in hardware.json (the L2 an XCD from the device's properties where torch reports one)."""
    arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0]
    table = json.loads(HARDWARE.read_text())
    if arch not in table:
        raise SystemExit(
            f"--cold: no caches for {arch or 'this device'} in {HARDWARE}: add its MALL and L2 there"
        )
    entry = table[arch]
    l2 = int(getattr(props, "L2_cache_size", 0) or 0) or int(entry["l2_bytes_per_xcd"])
    return int(entry["mall_bytes"]) + l2 * int(entry["xcds"])


def cold_inputs(inputs: dict, mutable, min_bytes: int) -> list[str]:
    """The inputs a cold call reads from copies of their own: every tensor the contract does not let a kernel
    write (not in `mutable`) of `min_bytes` or more (a layer's weights; a scale, an index, a row of activations stay
    one copy)."""
    import torch

    return [
        n
        for n, v in inputs.items()
        if torch.is_tensor(v) and n not in mutable and v.numel() * v.element_size() >= min_bytes
    ]


def cold_copies(
    nbytes: int, caches: int, span: int, contenders: int, free_bytes: int, asked: int = 0
) -> tuple[int, int]:
    """(K, the K wanted): copies of the cold inputs (`nbytes` a copy) a contender's calls take in turn, so that no
    call finds them in the caches nor in the address translation of the last: K x nbytes past twice the caches and
    past `span` bytes of addresses (the weights of a model's other layers between two calls of one in serving),
    at least 2; `asked` > 0 sets it. Every contender's copies fit in half the card's free memory, or K is cut."""
    if nbytes <= 0:
        return 1, 1
    wanted = asked if asked > 0 else max(2, 2 * caches // nbytes + 1, span // nbytes + 1)
    room = int(free_bytes // 2 // (nbytes * max(1, contenders)))
    return max(1, min(wanted, room)), wanted


def rotating(fns: list):
    """One callable for `fns`, each call the next of them in turn: captured in a graph, the graph's i-th call is
    bound to fns[i % len(fns)], so that two calls in a row never read the same copy."""
    turn = [0]

    def call():
        fn = fns[turn[0] % len(fns)]
        turn[0] += 1
        return fn()

    call.copies = len(fns)
    return call


def cold_calls(k: int, calls: int = 32) -> int:
    """The calls of a replay's graph for K copies: at least `calls` and two rounds of the copies, whole rounds."""
    n = max(calls, 2 * k)
    return -(-n // k) * k


def bandwidth_tbs(nbytes: int, us: float) -> float:
    """Terabytes a second of `nbytes` read in `us` microseconds (nan for no time)."""
    return nbytes / us / 1e6 if us and us == us and us > 0 else float("nan")


def schema_constants(schema) -> dict:
    """The axes a schema fixes, by name: an int axis of one value, a derived axis the schema decided (an int)."""
    constants = {}
    for name, spec in (schema.axes or {}).items():
        if spec.is_var:
            continue
        if spec.kind == "int" and spec.lo == spec.hi:
            constants[name] = spec.lo
        elif isinstance(spec.expr, int):
            constants[name] = spec.expr
    return constants


def load_companion(spec: str):
    """--beside's function, `module:function` or `file.py:function`: (a row's axes, the device) -> a closure that
    launches the work the framework runs on another stream beside the op, once, on its own inputs (or None)."""
    import importlib
    import importlib.util

    where, _, name = spec.rpartition(":")
    if not where or not name:
        raise SystemExit(f"--beside {spec}: MODULE:FUNCTION or FILE.py:FUNCTION")
    if where.endswith(".py"):
        if not Path(where).is_file():
            raise SystemExit(f"--beside {spec}: no file {where}")
        found = importlib.util.spec_from_file_location(f"opcheck_beside_{Path(where).stem}", where)
        module = importlib.util.module_from_spec(found)
        found.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    factory = getattr(module, name, None)
    if not callable(factory):
        raise SystemExit(f"--beside {spec}: {where} has no function {name}")
    return factory


def beside_call(fn, launch, main, side, fork, join, scope=None):
    """One call of `fn` beside the companion's `launch`, in vLLM's order for a side stream: `fork` recorded on `main`;
    on `side` the fork waited, the companion launched, `join` recorded; on `main` the call, the join waited, and the
    companion's output added to the call's output of its shape (None where the companion returns none, or the call
    no output of that shape). `scope(part)` wraps each part, "companion", "op" and "add" (the kernel tracer's
    scopes). Returns the call's result and the sum. With no `launch` the call alone (`companion_for`)."""
    import contextlib

    import torch

    scope = scope or (lambda part: contextlib.nullcontext())
    if launch is None:
        with scope("op"):
            return fn(), None
    fork.record(main)
    with torch.cuda.stream(side):
        fork.wait(side)
        with scope("companion"):
            beside = launch()
        join.record(side)
    with scope("op"):
        result = fn()
    join.wait(main)
    if not torch.is_tensor(beside):
        return result, None
    mine = next((t for t in _outputs(result) if t.shape == beside.shape), None)
    if mine is None:
        return result, None
    with scope("add"):
        return result, mine + beside


def companion_for(name: str, launch, baseline_only: bool):
    """The companion beside a contender's call: every contender's, or with --beside-baseline-only the baseline's
    alone, every other contender's call then alone on the same clock (a fused op that runs that work itself: a
    shared expert in its launches, held to the baseline's segment beside it)."""
    return launch if name == "baseline" or not baseline_only else None


def doubled_companion(baseline_kernels: list, launch) -> str:
    """--beside-baseline-only puts the companion beside the baseline: a baseline that launches the companion's kernels
    itself (the fused op's own baseline, which runs the shared expert in series) then runs that work twice, and its
    concurrent time reads high. MiniMax-M3.1's MoE op with the shared expert folded in read 1.66 / 1.49 / 1.16x at 8 / 16
    / 64 rows so; against the routed-only op's baseline with the shared GEMM beside it, 1.29 / 1.21 / 1.04x. Named
    where the two share a kernel."""
    from .census import kernels_of_a_call

    try:
        theirs = {k for k, _ in kernels_of_a_call(launch)}
    except Exception:  # noqa: BLE001 -- the companion's own failure is said where its clock is
        return ""
    both = [k for k in dict.fromkeys(baseline_kernels) if k in theirs]
    if not both:
        return ""
    return (
        f"(!) the baseline launches the companion's {' '.join(k[:22] for k in both[:3])} itself: beside it that work "
        "runs twice and the baseline's concurrent time reads high; give --beside-baseline-only a baseline without it "
        "(the op the fused one replaces)"
    )


BESIDE_PARTS = ("companion", "op", "add")


def beside_us(fns: list, launch, calls: int = 50) -> dict:
    """The concurrent clock's microseconds a call: each of `fns` (--cold's copies, or the one call) beside `launch` in
    a CUDA graph of its own (`beside_call`), the graphs replayed in turn, `calls` replays at least (whole rounds of the
    copies), each after validate's flush (a 1 GiB read). `segment`: fork to the add's end, timing events on the
    replaying stream either side of the graph, the median, with no kernel tracer on: under it the streams did not
    overlap (MiniMax-M3's MoE at 64 rows: the segment read the parts' sum and ~12 us, the op 81.7 us beside the
    shared expert as alone, where serving's trace has them overlapped, the op at 112). `companion`, `op`, `add`: each
    part's kernels' traced time (validate's kernel tracer, its scopes), the mean (nan for a part that launched nothing),
    in replays of their own on the tracer: where to look, not what overlap costs."""
    import statistics
    import uuid

    import torch

    from aklr.core.utils.testing import (
        _collect_scope_times,
        _kernel_bench_session,
        cuda_graph_without_gc,
        flush_l2_cache,
    )

    stream, side = torch.cuda.Stream(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())  # the inputs are written on the caller's stream
    fork, join = torch.cuda.Event(), torch.cuda.Event()
    prefix = f"aklr.beside.{uuid.uuid4().hex}."
    calls = -(-calls // len(fns)) * len(fns)

    def captured(scope=None):
        graphs = []
        for fn in fns:
            graph = torch.cuda.CUDAGraph()
            with cuda_graph_without_gc(graph, stream=stream):
                beside_call(fn, launch, stream, side, fork, join, scope)
            graphs.append(graph)
        return graphs

    with torch.cuda.stream(stream):
        for fn in fns:  # each call's per-stream state, on both streams, before the capture
            beside_call(fn, launch, stream, side, fork, join)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(calls)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(calls)]
        graphs = captured()
        for i in range(calls):
            flush_l2_cache()
            starts[i].record(stream)
            graphs[i % len(graphs)].replay()
            ends[i].record(stream)
        torch.cuda.synchronize()
        del graphs
        with _kernel_bench_session() as (profiler, session):
            graphs = captured(lambda part: profiler.scope(prefix + part))
            try:
                for i in range(calls):
                    flush_l2_cache()
                    graphs[i % len(graphs)].replay()
                torch.cuda.synchronize()
            finally:
                profiler.deactivate(session, flushing=True)
            data = profiler.get_data(session)
            del graphs
    out = {"segment": statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends)) * 1e3}
    for part in BESIDE_PARTS:
        times = _collect_scope_times(data, prefix + part)
        out[part] = sum(times) / calls * 1e3 if times else float("nan")
    return out


def beside_line(
    name: str, readings: list, base: list | None, alone: float = float("nan"), companion: bool = True
) -> str:
    """A contender's concurrent clock, the mean of its readings (`beside_us`'s; `companion` False: its call alone on
    that clock), and where it is not the baseline its ratios to the baseline's (segment / op) next to `alone`, its
    ratio to the baseline on validate's clock."""
    mean = {part: _mean([r[part] for r in readings]) for part in ("segment", *BESIDE_PARTS)}
    line = (
        f"{'':9s}  {name:10s} {'beside' if companion else 'alone, the companion beside the baseline only'}: "
    )
    line += f"segment {mean['segment']:.2f} us, op {mean['op']:.2f} us"
    line += f" (companion {mean['companion']:.2f}, add {mean['add']:.2f})" if companion else ""
    if base and name != "baseline":
        theirs = {part: _mean([r[part] for r in base]) for part in ("segment", "op")}
        segment, op = (theirs[p] / mean[p] if mean[p] else float("nan") for p in ("segment", "op"))
        line += f"  = {segment:.2f}x / {op:.2f}x the baseline beside (segment / op), {alone:.2f}x alone (validate)"
    return line


def _failure(error) -> str:
    """A contender's row when it fails: out of memory is a measurement that did not happen, not a wrong kernel."""
    import torch

    text = f"{type(error).__name__}: {str(error)[:150]}"
    if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower():
        torch.cuda.empty_cache()
        return f"UNMEASURED: {text}"
    return f"NO: {text}"


def _outputs(result) -> list:
    """The tensors a call returned, in a fixed order."""
    import torch

    if torch.is_tensor(result):
        return [result]
    values = [v for _, v in sorted(result.items())] if isinstance(result, dict) else list(result)
    return [v for v in values if torch.is_tensor(v)]


def _bitwise(a: list, b: list) -> bool:
    """Whether two calls' outputs are the same bits (NaN codes included)."""
    import torch

    return len(a) == len(b) and all(
        x.shape == y.shape
        and x.dtype == y.dtype
        and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        for x, y in zip(a, b)
    )


def worst_row_db(a: list, b: list) -> float:
    """The least SQNR of a row (the first dimension) of a call's floating outputs against the first call's: inf where
    no row differs. A race shows in one row (MiniMax-M3.1's draft attention: each request's fifth query row at 29.1 dB,
    the whole output at 36.5); an atomic sum's order, at the last bits of every row. The forge driver reads its
    reruns of a case with it too: stress and the driver's gate measure alike."""
    import torch

    worst = math.inf
    for x, y in zip(a, b):
        if x.dim() == 0 or x.shape != y.shape or not x.is_floating_point():
            continue
        x2, y2 = x.float().reshape(x.shape[0], -1), y.float().reshape(y.shape[0], -1)
        noise, signal = (x2 - y2).pow(2).sum(1), y2.pow(2).sum(1)
        differs = torch.isfinite(noise) & (noise > 0)
        if differs.any():
            worst = min(
                worst, float((10 * torch.log10(signal[differs].clamp_min(1e-30) / noise[differs])).min())
            )
    return worst


def _hip():
    """The HIP runtime torch loaded: a stream another copy of libamdhip64 creates is an invalid argument to torch's
    (an image with its own ROCm under the venv has two)."""
    import ctypes

    import torch

    torch.cuda.init()
    with open("/proc/self/maps") as maps:
        paths = {line.split()[-1] for line in maps if "libamdhip64.so" in line}
    if len(paths) != 1:
        raise RuntimeError(f"expected one loaded libamdhip64, found {sorted(paths) or 'none'}")
    return ctypes.CDLL(paths.pop())


_MASKED_STREAMS: dict = {}


def masked_stream(device, cus: int):
    """A stream whose kernels run on `cus` of the GPU's CUs, spread evenly over them
    (hipExtStreamCreateWithCUMask), one a process for each count: one made for every row and never destroyed ran a
    process of 72 rows out (`hipExtStreamCreateWithCUMask returned 2` and out of memory from about the 60th)."""
    import ctypes

    import torch

    if (str(device), cus) in _MASKED_STREAMS:
        return _MASKED_STREAMS[str(device), cus]
    total = torch.cuda.get_device_properties(device).multi_processor_count
    words = (ctypes.c_uint32 * ((total + 31) // 32))()
    for i in range(min(cus, total)):
        j = i * total // cus
        words[j // 32] |= 1 << (j % 32)
    handle = ctypes.c_void_p()
    code = _hip().hipExtStreamCreateWithCUMask(ctypes.byref(handle), len(words), words)
    if code:
        raise RuntimeError(f"hipExtStreamCreateWithCUMask returned {code}")
    stream = _MASKED_STREAMS[str(device), cus] = torch.cuda.ExternalStream(handle.value, device=device)
    return stream


FILLS = (0xA5, 0x5A)  # the two bytes an output is filled with to find what a call leaves unwritten


def _raw(tensor):
    """A tensor's bytes, an element a row (None for one whose bytes are not one block of its own)."""
    import torch

    if not torch.is_tensor(tensor) or not tensor.is_contiguous() or tensor.numel() == 0:
        return None
    return tensor.reshape(-1).view(torch.uint8).view(tensor.numel(), tensor.element_size())


def _names(result) -> list[str]:
    """The names of a call's outputs, in `_outputs`'s order."""
    import torch

    if torch.is_tensor(result):
        return ["out"]
    if isinstance(result, dict):
        return [n for n, v in sorted(result.items()) if torch.is_tensor(v)]
    return [str(i) for i, v in enumerate(result) if torch.is_tensor(v)]


def spans(mask) -> str:
    """The flat ranges of a boolean element mask, as [a:b] (the first three)."""
    import torch

    where = torch.nonzero(mask.reshape(-1)).reshape(-1).tolist()
    runs: list[list[int]] = []
    for i in where:
        if runs and runs[-1][1] == i:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    shown = ", ".join(f"[{a}:{b}]" for a, b in runs[:3])
    return shown + (f" and {len(runs) - 3} more" if len(runs) > 3 else "")


def _unwritten(outputs: list, replay) -> list:
    """Each output's elements a call leaves as they were (filled with each of FILLS before a replay, the same fill
    after it), or None for an output whose bytes are not one block of its own."""
    masks = []
    for tensor in outputs:
        raw = _raw(tensor)
        if raw is None:
            masks.append(None)
            continue
        kept = None
        for fill in FILLS:
            for other in outputs:
                if (other_raw := _raw(other)) is not None:
                    other_raw.fill_(fill)
            replay()
            same = (raw == fill).all(1)
            kept = same if kept is None else kept & same
        masks.append(kept)
    return masks


def _differs(a: list, b: list, skips: list):
    """Per output, the elements whose bytes differ outside `skips` (None where the outputs cannot be compared
    that way: then compared whole)."""
    import torch

    if len(a) != len(b):
        return None
    out = []
    for x, y, skip in zip(a, b, skips):
        rx, ry = _raw(x), _raw(y)
        if rx is None or ry is None or x.shape != y.shape or x.dtype != y.dtype:
            whole = torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
            out.append(None if whole else torch.ones(max(1, x.numel()), dtype=torch.bool, device=x.device))
            continue
        diff = (rx != ry).any(1)
        if skip is not None:
            diff &= ~skip
        out.append(diff if diff.any() else None)
    return out


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def baseline_unwritten(call, names: list[str]):
    """The framework's call's outputs that it leaves as they were, by name: each output filled with each of FILLS
    before the call, as it returns them (a buffer it keeps between calls) or as torch allocates them in the call
    (the empty family: torch.zeros, torch.full and the like are not filled), the same fill after it; once the
    call has run twice, a first call that sets up its buffers left out. ({name: mask or None}, the outputs it
    could not fill: allocated where no fill reaches)."""
    import torch

    call()  # a framework's call that sets itself up on its first (buffers it keeps between calls) does so here
    plain = call()
    _sync()
    kept: dict = {}
    unfilled: set[str] = set()
    for fill in FILLS:
        made: list = []
        reals = {
            "empty": torch.empty,
            "empty_like": torch.empty_like,
            "empty_strided": torch.empty_strided,
        }
        real_new = torch.Tensor.new_empty

        def filled(real, fill=fill, made=made):
            def make(*args, **kwargs):
                tensor = real(*args, **kwargs)
                if tensor.is_cuda and (raw := _raw(tensor)) is not None:
                    raw.fill_(fill)
                    made.append((tensor.data_ptr(), tensor.numel() * tensor.element_size()))
                return tensor

            return make

        for name in names:
            if (raw := _raw(plain.get(name))) is not None:
                raw.fill_(fill)
        for attr, real in reals.items():
            setattr(torch, attr, filled(real))
        torch.Tensor.new_empty = filled(real_new)
        try:
            outs = call()
            _sync()
        finally:
            for attr, real in reals.items():
                setattr(torch, attr, real)
            torch.Tensor.new_empty = real_new
        for name in names:
            tensor, before = outs.get(name), plain.get(name)
            raw = _raw(tensor)
            reached = raw is not None and (
                (before is not None and tensor.data_ptr() == before.data_ptr())
                or any(a <= tensor.data_ptr() < a + n for a, n in made)
            )
            if not reached:
                unfilled.add(name)
                continue
            same = (raw == fill).all(1)
            kept[name] = same if name not in kept else kept[name] & same
    return {n: kept.get(n) for n in names if n not in unfilled}, sorted(unfilled)


def stress(
    fns, verify, device, eager=200, replays=100, masked=(16, 64), masked_calls=20, pairs=50, baseline=None
) -> dict:
    """A kernel's calls on two input sets, each output bitwise against its set's first call: `eager` calls
    alternating the sets, every torch.empty prefilled with random bytes (what scratch a call finds dirty);
    `replays` CUDA graph replays, the outputs set to NaN before each and torch.empty filled with 0xA5 inside
    the graph; calls on streams limited to `masked` CUs (a hand-off that waits on a workgroup not yet
    resident hangs or reads stale words there); `pairs` times the two sets at once on two streams. A call
    whose bits differ is checked against the contract: `wrong` counts the ones it fails. torch.empty_like
    and Tensor.new_empty are not prefilled.

    What a call leaves unwritten is found first, on each set's graph: every output filled with each of FILLS
    before a replay and the same fill after it (MiniMax-M3.1's glue front left sorted_weights past num_valid as
    it was: its graph replays, the outputs set to NaN, differed there every time). Those elements are left out of
    every comparison, and named (`unwritten`); every element written has to keep its bits. With `baseline` (the
    framework's call on set 0's inputs, returning its outputs by name), what the candidate leaves unwritten has
    to be what the framework's call leaves too (`baseline unwritten`: a downstream kernel may read the whole
    length); an output the framework allocates where no fill reaches is named unmeasured."""
    import torch

    real_empty = torch.empty

    def dirty_empty(*args, **kwargs):
        tensor = real_empty(*args, **kwargs)
        if tensor.is_cuda and tensor.numel():
            raw = tensor.reshape(-1).view(torch.uint8)
            if torch.cuda.is_current_stream_capturing():
                raw.fill_(0xA5)
            else:
                raw.random_(0, 256)
        return tensor

    first = [fn() for fn in fns]
    torch.cuda.synchronize()
    for k, result in enumerate(first):
        verify(k, result)
    names = _names(first[0])
    counts = {"eager": 0, "graph": 0, "two streams": 0, "wrong": 0} | {f"{c} CUs": 0 for c in masked}
    counts["worst dB"] = (
        math.inf
    )  # the least SQNR of a row of a call that differed, against its set's first call
    graphs, holders = [], []
    torch.empty = dirty_empty
    try:
        for fn in fns:
            fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                holders.append(fn())
            graphs.append(graph)

        def replay(k):
            def run():
                graphs[k].replay()
                torch.cuda.synchronize()

            return run

        skips = [_unwritten(_outputs(holders[k]), replay(k)) for k in range(len(fns))]
        counts["unwritten"] = {
            n: f"{int(m.sum())} {spans(m)}" for n, m in zip(names, skips[0]) if m is not None and m.any()
        }
        if baseline is not None:
            # the framework's call with its own outputs; one that needs the contract's buffers handed, with them,
            # where a copy into them reads as written: what it then seems to write is named unmeasured, no failure
            handed, theirs, unmeasured, why = False, {}, list(names), ""
            for handed in (False, True):
                try:
                    theirs, unmeasured = baseline_unwritten(lambda handed=handed: baseline(handed), names)
                    break
                except Exception as error:  # noqa: BLE001 -- said in the record, the stress goes on
                    why = f"{type(error).__name__}: {str(error)[:120]}"
            leaves = []
            for n, mine in zip(names, skips[0]):
                if mine is None or not mine.any() or n in unmeasured:
                    continue
                base = theirs.get(n)
                writes = mine if base is None else mine & ~base.reshape(mine.shape)
                if writes.any():
                    leaves.append(f"{n}{spans(writes)} ({int(writes.sum())})")
            if handed and leaves:
                unmeasured, leaves = sorted({*unmeasured, *(n for n in names)}), []
                why = why or "its call takes the contract's output buffers, and may copy into them"
            checked = [
                n for n, m in zip(names, skips[0]) if m is not None and m.any() and n not in unmeasured
            ]
            left = any(m is not None and m.any() for m in skips[0])
            counts["baseline unwritten"] = (
                (
                    ("the framework's call writes what the candidate leaves: " + "; ".join(leaves))
                    if leaves
                    else ("within the framework's" if checked or not left else "not measured")
                )
                + (f"; unmeasured for {', '.join(unmeasured)}" if unmeasured else "")
                + (f" ({why})" if why else "")
            )
        clean = [[t.clone() for t in _outputs(result)] for result in first]

        def tally(kind, k, result):
            differs = _differs(_outputs(result), clean[k], skips[k])
            if differs is not None and all(d is None for d in differs):
                return
            counts[kind] += 1
            counts["worst dB"] = min(counts["worst dB"], worst_row_db(_outputs(result), clean[k]))
            if "first diff" not in counts:  # where the first differing call differed, and with how many NaN
                parts = []
                for n, d, t in zip(names, differs or [], _outputs(result)):
                    if d is None:
                        continue
                    flat = t.reshape(-1)
                    nans = int(torch.isnan(flat[d.reshape(-1)]).sum()) if t.is_floating_point() else 0
                    parts.append(f"{n}{spans(d)} ({int(d.sum())}, {nans} NaN)")
                counts["first diff"] = f"{kind}: " + ("; ".join(parts) or "the outputs' count or shape")
            try:
                verify(k, result)
            except Exception:  # noqa: BLE001 -- the contract's verdict on the differing call
                counts["wrong"] += 1

        began = time.perf_counter()
        for i in range(eager):
            result = fns[i % 2]()
            torch.cuda.synchronize()
            tally("eager", i % 2, result)
        counts["ms a call: all CUs"] = 1e3 * (time.perf_counter() - began) / max(1, eager)
        for i in range(replays):
            k = i % 2
            for tensor in _outputs(holders[k]):
                if tensor.is_floating_point():
                    tensor.fill_(float("nan"))
            graphs[k].replay()
            torch.cuda.synchronize()
            tally("graph", k, holders[k])
        for cus in masked:
            stream = masked_stream(device, cus)
            began = time.perf_counter()
            for i in range(masked_calls):
                with torch.cuda.stream(stream):
                    result = fns[i % 2]()
                stream.synchronize()
                tally(f"{cus} CUs", i % 2, result)
            # the mask's evidence: a kernel that fills the GPU runs slower on fewer CUs
            counts[f"ms a call: {cus} CUs"] = 1e3 * (time.perf_counter() - began) / masked_calls
        streams = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        for _ in range(pairs):
            torch.cuda.synchronize()
            results = []
            for k, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    results.append(fns[k]())
            torch.cuda.synchronize()
            for k, result in enumerate(results):
                tally("two streams", k, result)
    finally:
        torch.empty = real_empty
        # a row's graphs and what they hold go with the row: kept, they ran a process of 72 rows out of memory
        graphs.clear()
        holders.clear()
        torch.cuda.empty_cache()
    return counts


_DRIVER = Path(__file__).resolve().parents[1] / "forge_task" / "assets" / "aklr_forge_driver.py"


_DRIVER_MODULE: list = []


def _driver():
    """The forge driver's template, for its reading of a bound's compare (`_bound_margin`) and of a margin that
    shrank (`_shrank`): one line format for both tools. Loaded once."""
    import importlib.util

    if not _DRIVER_MODULE:
        spec = importlib.util.spec_from_file_location("fuse_kernel_opcheck_driver", _DRIVER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _DRIVER_MODULE.append(module)
    return _DRIVER_MODULE[0]


def against_framework(
    contract, workload_schema, bounds: dict, produced: dict, expected: dict, against: str
) -> list:
    """Each bounded tensor of `produced` against `expected` (the framework's baseline's, or the reference's): the
    bound's own compare read as err, bound and margin (the forge driver's `_bound_margin`), the verdict the contract's
    own check's (an op's check may read more than its bounds). Elements past a bound the check does not compare (a slot
    two rows write) are left out of err, margin and the worst slice, and counted in the measure."""
    driver = _driver()
    mine = {n: produced[n] for n in bounds if produced.get(n) is not None}
    given = {n: v for n, v in expected.items() if v is not None}
    try:
        failed = contract.reference.check(mine, given, workload_schema)
    except Exception as error:  # noqa: BLE001 -- a check that cannot read the outputs rejects them
        failed = {n: f"the check raised {type(error).__name__}: {error}" for n in bounds}
    rows = []
    for name, bound in bounds.items():
        if produced.get(name) is None or expected.get(name) is None:
            continue
        try:
            row = driver._bound_margin(bound, produced[name], expected[name], against)
            if not row["passed"] and name not in failed:
                skipped = driver._uncompared(
                    contract.reference.check, workload_schema, bound, mine, given, name, failed
                )
                if skipped is not None:
                    row = driver._compared_margin(bound, produced[name], expected[name], skipped, against)
        except Exception as error:  # noqa: BLE001 -- shapes or dtypes the bound cannot set side by side
            row = {"err": None, "bound": None, "margin": None, "unit": ""}
            row["measure"] = f"cannot be compared with {against}: {type(error).__name__}: {error}"[:300]
            failed = {**failed, name: row["measure"]}
        rows.append({"output": name, **row, "passed": name not in failed})
    return rows


def _worst(kept: list, now: list) -> list:
    """Of two trials' rows, a tensor's: a failing one first, then the least margin (the largest error without one)."""

    def room(row: dict) -> float:
        if not row.get("passed", True):
            return -math.inf
        if row.get("margin") is not None:
            return row["margin"]
        return -(row.get("err") or 0.0)

    out = {row["output"]: row for row in kept}
    for row in now:
        if row["output"] not in out or room(row) < room(out[row["output"]]):
            out[row["output"]] = row
    return list(out.values())


def _framework_line(where: str, row: dict, prefix: str = "baseline_accuracy") -> str:
    unit = row.get("unit", "")

    def shown(value) -> str:
        return "-" if value is None else f"{value:.3g}{unit}"

    verdict = "" if row.get("passed", True) else " FAIL"
    line = (
        f"{prefix}: {where} {row['output']} err {shown(row['err'])} / bound {shown(row['bound'])} / margin "
        f"{shown(row['margin'])} ({row['measure']})"
    )
    piece = row.get("slice")
    if piece:  # the forge driver's reading, row by row (and by a row's heads)
        line += (
            f"; worst slice {row['output']}[{', '.join(map(str, piece['at']))}] by {piece['by']} (of "
            f"{piece['slices']}): err {shown(piece['err'])} / margin {shown(piece['margin'])}"
        )
        if piece.get("under_whole") is not None:
            line += f", {piece['under_whole']:.3g}{unit} under the whole"
    return line + verdict


def worst_slice(rows: list | None) -> tuple[str, dict | None]:
    """The table's worst slice: of a contender's tensors read row by row (and by a row's heads, the forge driver's
    `_sliced`), the slice of the least margin by its share of the bound, as `margin@[index]`; and its row."""
    found = [r for r in rows or [] if r.get("slice")]
    if not found:
        return "-", None

    def room(row: dict) -> float:
        piece = row["slice"]
        return piece["margin"] / abs(piece["bound"]) if piece.get("bound") else piece["margin"]

    row = min(found, key=room)
    piece = row["slice"]
    return f"{piece['margin']:.3g}{piece['unit'].strip()}@[{','.join(map(str, piece['at']))}]", row


def least_margin(rows: list | None) -> str:
    """A column of the table: a contender's least margin over its tensors (by its share of the bound: an SQNR's dB
    and a tolerance's room are not one unit), FAIL where a tensor failed, - where nothing was read."""
    if not rows:
        return "-"
    if any(not row.get("passed", True) for row in rows):
        return "FAIL"
    read = [r for r in rows if isinstance(r.get("margin"), (int, float)) and r["margin"] == r["margin"]]
    if not read:
        return "-"
    row = min(read, key=lambda r: r["margin"] / abs(r["bound"]) if r.get("bound") else r["margin"])
    return f"{row['margin']:.3g}{row.get('unit', '')}"


START_ACCURACY = "start_accuracy.json"


def start_margins(given: str, places: list[Path]) -> tuple[dict, str]:
    """The starting kernel's margins against the reference, {(case, tensor): row}, of a forge run's
    start_accuracy.json (prepare's check of the starting kernel): `given`, else the first of `places` holding one;
    and where they came from ("" for none)."""
    found = (
        Path(given)
        if given
        else next((p / START_ACCURACY for p in places if (p / START_ACCURACY).is_file()), None)
    )
    if found is None:
        return {}, ""
    try:
        kept = json.loads(found.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        if given:
            raise SystemExit(f"--start-accuracy {given}: {error}") from error
        return {}, ""
    return {(row["case"], row["output"]): row for row in kept.get("rows", []) if "case" in row}, str(found)


def shrunk(start: dict, cases: list[str], rows: list) -> list[dict]:
    """The tensors whose margin against the reference is under half the starting kernel's at the same case (the
    forge driver's `_shrank`): {output, start, margin, unit}."""
    out = []
    for row in rows or []:
        before = next((start[(c, row["output"])] for c in cases if (c, row["output"]) in start), None)
        if before is not None and _driver()._shrank(before.get("margin"), row.get("margin")):
            out.append({"output": row["output"], "start": before["margin"], "margin": row["margin"]})
            out[-1]["unit"] = row.get("unit", "")
    return out


def clock_order(contenders: list, k: int) -> list:
    """The order pass `k` of a row's clocks reads its contenders in, a row of a Williams square: over as many passes
    as contenders each takes every place, and each follows every other once (twice as many passes for an odd count).
    A contender read later in a pass reads slower: MiniMax-M3.1's MoE, two builds of one config 3-5% apart at 136-192
    rows on validate's clock, the other way on the replay's, and a config's sweep took that place for its own gain or
    loss; an order shuffled every pass brought the two within 1.4% at most rows. A plain rotation would leave each
    contender after the same one every pass."""
    n = len(contenders)
    if n < 2:
        return list(contenders)
    base, low, high = [0], 1, n - 1
    while len(base) < n:  # 0, 1, n-1, 2, n-2, ...
        base.append(low if len(base) % 2 else high)
        low, high = (low + 1, high) if len(base) % 2 == 0 else (low, high - 1)
    row = k % (2 * n if n % 2 else n)
    order = [contenders[(b + row) % n] for b in base]
    return order[::-1] if row >= n else order


def _candidate(name: str) -> bool:
    """Whether a contender is one of --kernel's directories, not a committed file or the baseline."""
    return name == "candidate" or name.startswith("c:")


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def start_name(given: str, kernel_dirs: list[Path], incumbent: bool) -> str | None:
    """The contender this run's gains are read against (--start): a --kernel directory (by its path or name), the
    incumbent, or an --also file's name; by default the incumbent where the schema has one, else none."""
    if not given:
        return "incumbent" if incumbent else None
    for d in kernel_dirs:
        if given in (str(d), d.name) or Path(given).resolve() == d.resolve():
            return "candidate" if len(kernel_dirs) == 1 else f"c:{d.name}"
    return given


def against_start(rows: dict, start: str | None) -> tuple[dict[str, str], str]:
    """Each contender's ratio to this run's start on both clocks, `  = Ax / Bx the start (NAME)`, and, where the start
    has no time in the row (it did not build, or failed there), the line that says so: then no contender gets a
    ratio but the baseline's, as a ratio between two candidates is no gain (MiniMax-M3.1's MoE op at 128 rows: a
    change read -4.2% against another candidate while the start had not built, and -1.4% / +2% against the start
    in the same round)."""
    if not start:
        return {}, ""
    origin = rows.get(start)
    if origin is None or len(origin) == 1:
        why = (
            "is not among the contenders (it did not build)"
            if origin is None
            else f"has no time ({origin[0]})"
        )
        return {}, (
            f"(!) no start in this run: {start} {why}: each contender's microseconds stand alone, and a ratio between "
            "two of them is no gain"
        )
    out = {}
    for name, row in rows.items():
        if name in ("baseline", start) or len(row) == 1:
            continue
        out[name] = (
            f"  = {_mean(origin[2]) / _mean(row[2]):.2f}x / {_mean(origin[3]) / _mean(row[3]):.2f}x the start ({start})"
        )
    return out, ""


def baseline_copies(baseline_cls, handed: frozenset[str] | None = None) -> list[tuple[str, bool]]:
    """(line, in the bench's time) of each statement of a baseline's `baseline` method that copies into one of its
    own arguments (`out.copy_(result)`). The bench's call (ContractWorkload.assemble_call) hands a baseline the inputs
    and the required outputs, the ones the caller passes; an allocated output's argument is None there, so a copy
    into it (behind its `is not None`) runs only for a caller that hands the buffer itself, and is no part of the
    baseline's time: `handed`, the arguments the bench fills (the contract's inputs and required outputs), tells the
    two apart; without it every copy counts. A copy the bench runs slows the baseline by a copy the framework need not
    make (a hand-written sweep's baseline copied vLLM's result into its output: MXFP8 GEMM configs read 1.14-1.70x
    vLLM's call, 1.006-1.127x without the copy)."""
    import ast
    import inspect
    import textwrap

    method = getattr(baseline_cls, "baseline", None)
    try:
        source, first = inspect.getsourcelines(method)
        path = inspect.getsourcefile(method)
    except (OSError, TypeError):
        return []
    tree = ast.parse(textwrap.dedent("".join(source)))
    fn = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if fn is None:
        return []
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs} - {"self"}
    # a name bound to arguments (`for name, given in (("x_q", x_q), ...)`) stands for each of them
    stands = {p: {p} for p in params}
    for node in ast.walk(fn):
        if isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
            bound = {
                e.id
                for item in node.iter.elts
                if isinstance(item, ast.Tuple)
                for e in item.elts
                if isinstance(e, ast.Name) and e.id in params
            }
            if bound:
                for target in ast.walk(node.target):
                    if isinstance(target, ast.Name) and target.id not in params:
                        stands[target.id] = bound
    found = []
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("copy_", "index_copy_", "scatter_")
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in stands
        ):
            runs = handed is None or bool(stands[node.func.value.id] & handed)
            found.append((f"{path}:{first + node.lineno - 1}: {ast.unparse(node)}", runs))
    return found


def set_axes(axes: dict, sets: list[str]) -> dict:
    """A row's axes with `--set AXIS=EXPR` applied, each EXPR integer arithmetic of the row's axes (Kimi-K3's MLA
    decode at serving's keys: n_indices=1100*batch, n_offsets=batch+1; its files list 7500 keys a request)."""
    out = dict(axes)
    for item in sets:
        name, _, expr = item.partition("=")
        if not re.fullmatch(r"[\w\s+\-*/()]+", expr):
            raise SystemExit(f"--set {item}: integer arithmetic of the axes only")
        try:
            out[name.strip()] = int(eval(expr, {"__builtins__": {}}, dict(axes)))  # noqa: S307
        except Exception as error:  # noqa: BLE001
            raise SystemExit(f"--set {item}: {error}") from error
    return out


def axis_values(text: str) -> list[int]:
    """'1,2,4-8' -> [1, 2, 4, 5, 6, 7, 8]; '24-64/8' (the step `served` prints) -> [24, 32, ..., 64]"""
    out = []
    for part in filter(None, text.split(",")):
        span, _, step = part.partition("/")
        low, _, high = span.partition("-")
        out.extend(range(int(low), int(high or low) + 1, int(step or 1)))
    return out


def listing(records, min_speedup: float = 1.05, margin: float = 0.05):
    """What a scenario's workload lists miss, from opcheck's records (one per row and contender: `row`,
    `contender`, `right`, `validate_us`, `replay_us`, and `listed`, the stored speedup when the contender's file
    lists the row as served). Returns two lists of dicts:
      gaps    rows nothing is listed for where a committed kernel is right and `min_speedup` times the baseline
              on validate's clock (the fastest such kernel, its ratios on both clocks)
      better  rows where a committed kernel other than the listed one is right, lower by `margin` in a replay
              (what serving pays) and not higher on validate's clock (what decides which file is served): the
              listed kernel, the faster one, both clocks of each
    A row whose baseline or committed kernels have no time is left out. A row timed on serving's captured inputs
    (`"inputs": "served"`) is read from those records only: a contract-sampled baseline over a served kernel time
    made a 1.43x of two runs that each said nothing to take."""
    rows = by_row(records)
    wrong = {row for row, _, _ in wrong_listed(records)}
    gaps, better = [], []
    for row in sorted(rows):
        if (
            row in wrong
        ):  # a listed kernel wrong there: a person's call, not a listing's (wrong_listed names it)
            continue
        base = next((r for r in rows[row] if r["contender"] == "baseline"), None)
        committed = [
            r
            for r in rows[row]
            if r["contender"] != "baseline"
            and not _candidate(r["contender"])
            and r.get("right") == "yes"
            and r["validate_us"] == r["validate_us"]
        ]
        if not committed:
            continue
        listed = [r for r in committed if r.get("listed")]
        if not listed and any(r.get("lists") for r in rows[row] if r["contender"] != "baseline"):
            continue  # listed, not measured: CI's measurement makes it serve (awaiting), not a relist
        if not listed:
            # files of one scenario often hold the same kernel: among those within 2% of the fastest, the first
            # by name, so that neighbouring rows go to one file
            fastest = min(r["validate_us"] for r in committed)
            best = min(
                (r for r in committed if r["validate_us"] <= fastest * 1.02), key=lambda r: r["contender"]
            )
            if base and base["validate_us"] / best["validate_us"] >= min_speedup:
                gaps.append(
                    {
                        "row": row,
                        "kernel": best["contender"],
                        "validate": base["validate_us"] / best["validate_us"],
                        "replay": base["replay_us"] / best["replay_us"],
                        "saved_us": base["replay_us"] - best["replay_us"],
                    }
                )
            continue
        current = max(listed, key=lambda r: r["listed"])
        faster = [
            r
            for r in committed
            if r is not current
            and r["replay_us"] <= current["replay_us"] * (1 - margin)
            and r["validate_us"] <= current["validate_us"] * 1.01
        ]
        if faster:
            fastest = min(r["replay_us"] for r in faster)
            best = min((r for r in faster if r["replay_us"] <= fastest * 1.02), key=lambda r: r["contender"])
            better.append(
                {
                    "row": row,
                    "listed": current["contender"],
                    "listed_us": (current["validate_us"], current["replay_us"]),
                    "kernel": best["contender"],
                    "kernel_us": (best["validate_us"], best["replay_us"]),
                    "saved_us": current["replay_us"] - best["replay_us"],
                }
            )
    return gaps, better


def settle(lines) -> list[dict]:
    """opcheck --json records, read in order: a contender marked running with no result after it is a process that
    died (a GPU memory fault, Kimi-K3's MLA files at a row none lists): the last marked in its run is the one it died
    in, the rest of its row died with it. Each becomes an UNMEASURED record, which decides no row. A run opens with an
    `opcheck_begun` line: two runs in one file, or two files read together, settle apart."""
    out, pending = [], {}

    def died_here():
        last = list(pending)[-1:]
        for key, record in pending.items():
            why = (
                f"the process died running it ({record['running']}: a GPU fault?); rerun without it, or this row"
                if key in last
                else f"the process died running {last[0][2]} at {last[0][1]} before this row was written"
            )
            out.append(
                {
                    "scenario": key[0],
                    "row": key[1],
                    "contender": key[2],
                    **{k: record[k] for k in ("axis", "axes") if k in record},
                    "right": f"UNMEASURED: {why}",
                    "validate_us": float("nan"),
                    "replay_us": float("nan"),
                    "cold_us": float("nan"),
                }
            )
        pending.clear()

    for record in lines:
        if "opcheck_begun" in record:
            died_here()
            continue
        if "stress" in record:  # a stress verdict (`stress --json`): no clock, nothing a row is decided by
            continue
        key = (record.get("scenario"), record.get("row"), record.get("contender"))
        if "running" in record:
            pending.pop(key, None)  # marked again (its clock after its check): the latest mark is last
            pending[key] = record
            continue
        pending.pop(key, None)
        out.append(record)
    died_here()
    return out


def by_row(records) -> dict[int, list[dict]]:
    """The records by row; a row timed on serving's captured inputs keeps those records only, and a row timed at
    axes `--set` gave (not the points the files list) is no listing's evidence: left out."""
    rows: dict[int, list[dict]] = {}
    for record in records:
        if (
            record.get("inputs") == "set"
        ):  # timed off the files' points (--set): a timing, not a listing's evidence
            continue
        rows.setdefault(record["row"], []).append(record)
    for row, found in rows.items():
        if any(r.get("inputs") == "served" for r in found):
            rows[row] = [r for r in found if r.get("inputs") == "served"]
    return rows


def awaiting(records) -> list[tuple[int, str]]:
    """(row, file) where a committed file lists the row and nothing listed there is measured (a file committed
    before the measuring bot ran: Kimi-K3 vLLM's kda_core and latent_up_proj): it serves there once measured, and
    a relist would add one more unmeasured row. One that is wrong there will not pass the bot: `wrong_listed` names it."""
    out = []
    for row, found in sorted(by_row(records).items()):
        if any(r.get("listed") for r in found):
            continue
        names = [
            r["contender"]
            for r in found
            if r.get("lists") and r["contender"] != "baseline" and r.get("right") == "yes"
        ]
        if names:
            out.append((row, names[0]))
    return out


def unmeasured(record) -> bool:
    """A contender that ran out of memory: neither right nor wrong."""
    return str(record.get("right", "")).startswith("UNMEASURED")


def wrong_listed(records) -> list[tuple[int, str, str]]:
    """(row, kernel, its check) where the kernel a file lists for the row is not right: serving runs it there. On
    serving's own inputs that is a wrong answer in serving, which a listing of the other kernels hid (the row looked
    unlisted, and went to another file). A file that lists the row unmeasured and is wrong there is named too: the
    measuring bot will fail it, and the row then has no kernel."""
    return [
        (row, r["contender"], str(r.get("right")))
        for row, found in sorted(by_row(records).items())
        for r in found
        if r["contender"] != "baseline"
        and not _candidate(r["contender"])
        and (r.get("listed") or r.get("lists"))
        and r.get("right") != "yes"
        and not unmeasured(r)
    ]


def slower_listed(records, below: float = 1.0) -> list[tuple[int, str, float, float | None]]:
    """(row, kernel, baseline / kernel on validate's clock, the file's stored speedup) where the kernel a file lists
    is right but under `below` times the baseline on serving's own inputs: its file's speedup was measured on the
    contract's sampled inputs (a MoE's uniform routing reads more experts: the baseline ran 40% faster on Qwen3.8's
    served inputs), and serving runs the slower kernel there. Rows timed on the contract's inputs are left out."""
    out = []
    for row, found in sorted(by_row(records).items()):
        base = next((r for r in found if r["contender"] == "baseline"), None)
        if base is None or unmeasured(base) or not any(r.get("inputs") == "served" for r in found):
            continue
        for r in found:
            if (
                r["contender"] != "baseline"
                and not _candidate(r["contender"])
                and r.get("listed")
                and r.get("right") == "yes"
                and not unmeasured(r)
                and r["validate_us"] == r["validate_us"]
                and base["validate_us"] / r["validate_us"] < below
            ):
                out.append((row, r["contender"], base["validate_us"] / r["validate_us"], r.get("listed")))
    return out


def no_right_kernel(records) -> list[int]:
    """Rows where committed kernels were timed and none is right: only the baseline can serve there (a kernel that
    reads its shapes from a scenario it was not written for: Qwen3.8's MoE re-aimed at 2560/768, wrong or refused
    at every row). A listing that misses nothing there still needs a kernel."""
    rows: dict[int, list[bool]] = {}
    for row, found in by_row(records).items():
        for r in found:
            if r["contender"] != "baseline" and not _candidate(r["contender"]) and not unmeasured(r):
                rows.setdefault(row, []).append(r.get("right") == "yes")
    return sorted(row for row, right in rows.items() if not any(right))


def unmeasured_rows(records) -> list[int]:
    """Rows where a committed kernel ran out of memory, or the process died: whatever the rest found, that one is
    not known. One kept past the rows its file lists is not asked, and is not counted."""
    return sorted(
        row
        for row, found in by_row(records).items()
        if any(
            r["contender"] != "baseline"
            and not _candidate(r["contender"])
            and unmeasured(r)
            and "past the rows its file lists" not in str(r.get("right"))
            for r in found
        )
    )


def past_range_rows(records) -> list[int]:
    """Rows no committed kernel was timed at, each kept past the rows its file lists: nothing is known there, a
    listing's miss included (`--past-range` times them, at the risk of a GPU fault)."""
    out = []
    for row, found in by_row(records).items():
        files = [r for r in found if r["contender"] != "baseline" and not _candidate(r["contender"])]
        if files and all("past the rows its file lists" in str(r.get("right")) for r in files):
            out.append(row)
    return sorted(out)


def print_listing(records) -> None:
    gaps, better = listing(records)
    for row, kernel, check in wrong_listed(records):
        served = any(r.get("inputs") == "served" for r in by_row(records)[row])
        print(
            f"(!) row {row}: the listed kernel {kernel} is not right ({check})"
            + (" on serving's own inputs: serving gets a wrong answer there" if served else "")
        )
    waiting = awaiting(records)
    if waiting:
        files: dict[str, list[int]] = {}
        for row, name in waiting:
            files.setdefault(name, []).append(row)
        print(
            "rows a committed file lists with no measurement ("
            + "; ".join(f"{name}: {len(r)} rows, {r[0]}-{r[-1]}" for name, r in files.items())
            + "): they serve once the measuring bot times them; nothing to relist"
        )
    short = unmeasured_rows(records)
    if short:
        print(
            f"rows where a committed kernel was not measured ({', '.join(map(str, short))}: out of memory, or the "
            "process died): neither right nor wrong there; run those rows alone, or with a smaller --cold"
        )
    for row, kernel, ratio, stored in slower_listed(records):
        print(
            f"(!) row {row}: the listed kernel {kernel} is {ratio:.2f}x the baseline on serving's own inputs"
            + (f" (its file: {stored:.2f}x, on the contract's)" if isinstance(stored, (int, float)) else "")
            + ": serving runs a slower kernel there"
        )
    wrong = no_right_kernel(records)
    if wrong:
        print(
            f"rows where no committed kernel is right ({', '.join(map(str, wrong))}): only the baseline serves "
            "there; a kernel for them is new work, not a listing"
        )
    if gaps:
        print(
            "rows nothing is listed for, where a committed kernel is right and 1.05x the baseline on validate's clock:"
        )
        for g in gaps:
            print(
                f"  {g['row']:6d}  {g['kernel']}  {g['validate']:.2f}x validate, {g['replay']:.2f}x replay, "
                f"{g['saved_us']:.1f} us a call"
            )
    if better:
        print(
            "rows whose listed kernel another committed kernel beats by 5% in a replay without losing on validate's clock:"
        )
        for b in better:
            print(
                f"  {b['row']:6d}  listed {b['listed']} {b['listed_us'][0]:.2f} / {b['listed_us'][1]:.2f} us; "
                f"{b['kernel']} {b['kernel_us'][0]:.2f} / {b['kernel_us'][1]:.2f} us, {b['saved_us']:.1f} us a call"
            )
    past = past_range_rows(records)
    if past:
        print(
            f"rows past every committed file's own ({', '.join(map(str, past))}): none was timed there, so whether "
            "a listing misses them is not known; --past-range times them (a kernel can fault the GPU there)"
        )
    if not gaps and not better:
        print(
            "the workload lists miss nothing at the rows timed"
            + (" where a committed kernel is right" if wrong else "")
            + (f" (not at {', '.join(map(str, past))}: past every file's rows)" if past else "")
        )


def run(args) -> int:
    # line by line into a log: a GPU fault aborts the process, and a block-buffered stdout lost every row's table
    sys.stdout.reconfigure(line_buffering=True)
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    if getattr(args, "beside", ""):
        # HIP replays a small graph's side-stream branch on its launch stream, after the call's kernels, unless
        # DEBUG_HIP_GRAPH_MIN_OVERLAP is 0 (read when the runtime starts); a served step's graph runs it on a stream of
        # its own (MiniMax-M3's MoE at 64 rows beside vLLM's shared expert: the op 82.4 us without it, 102.0 with it,
        # its kernels 112 in serving's trace)
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            print(
                "opcheck --beside: the GPU runtime started before DEBUG_HIP_GRAPH_MIN_OVERLAP=0 was set: the companion "
                "may run after the call, not beside it (run opcheck in a process of its own)"
            )
        os.environ["DEBUG_HIP_GRAPH_MIN_OVERLAP"] = "0"
    import torch

    import aklr.core.utils.testing  # noqa: F401 -- the kernel tracer, before the process's first kernel
    from aklr.core.contract.fastkey import FastKeyCodec
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._input_sampler import InputSampler
    from aklr.core.validation.validators.bench._measure._op_bench import OpBench
    from aklr.core.validation.validators.bench._measure._output_check import OutputCheck
    from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
    from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent
    from aklr.core.validation.validators.bench.validator import BenchValidator
    from aklr.core.validation.validators.workload_key import WorkloadKey

    from . import chains
    from .census import kernels_of_a_call

    served_families = None
    said_served = False  # the served trace runs an AKLR file's kernels: said once
    if getattr(args, "served_trace", ""):  # the kernels the served step runs, to check the baseline against
        from op_census import trace as op_trace

        steps = op_trace.analyse(op_trace.load_events(args.served_trace), args.served_trace).steps
        served_families = {chains.family(n) for st in steps for n, _ in chains._kernels(st)}
    # the concurrent clock's companion, loaded before the process changes directory (a relative FILE.py is the caller's)
    beside_factory = load_companion(args.beside) if getattr(args, "beside", "") else None

    root = Path.cwd()
    if args.json:  # the process changes directory below: a relative path is the caller's
        args.json = str(Path(args.json).resolve())
        with Path(args.json).open("a") as out:  # a run's start: settle reads each run's dead contender apart
            out.write(json.dumps(begun_record(args.schema)) + "\n")
    work = Path(f"/tmp/opcheck_{os.getpid()}")
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    BenchValidator._join_process_group()
    os.chdir(root)
    registry = ContractRegistry.default()
    schema = registry.parse_schema(Path(args.schema).read_bytes(), args.schema)
    contract = registry.get(schema.contract_id)
    device = torch.device("cuda", torch.cuda.current_device())
    template = schema.workloads[0]
    # the row axis: the only one, else the one the file's workloads vary, else the first of the usual row names they
    # vary (Kimi-K3's MLA decode varies batch, n_indices and n_offsets together: batch), else n_tokens
    varying = [a for a in template.axes if len({str(w.axes.get(a)) for w in schema.workloads}) > 1]
    usual = [a for a in ("n_tokens", "batch", "m", "n_requests", "n_seqs") if a in varying]
    axis = args.axis or (
        next(iter(template.axes))
        if len(template.axes) == 1
        else (varying[0] if len(varying) == 1 else (usual[0] if usual else "n_tokens"))
    )
    constants = schema_constants(schema)
    served_inputs = _load_served(getattr(args, "inputs", ""), schema.contract_id, axis, constants)
    if axis not in template.axes:
        raise SystemExit(f"the contract's axes are {', '.join(template.axes)}: name the row axis with --axis")
    if args.rows:
        values = axis_values(args.rows)
    elif served_inputs:  # the rows serving ran: a capture's row counts need not be the file's
        values = sorted(served_inputs)
    else:
        values = sorted({w.axes[axis] for w in schema.workloads})
    if served_inputs and (missing := [v for v in values if v not in served_inputs]):
        print(f"(rows {missing} have no captured call: timed on the contract's inputs)")
    stored = {w.axes[axis]: w for w in schema.workloads}
    stored_by = {"incumbent": stored}  # per committed contender: what its file lists
    records = []

    everything = (args.also or "") == "all"
    scenario_dir = Path(args.schema).parent  # impls/<language>/<scenario>/: the scenario in every language
    paths = (
        [
            f
            for f in sorted(scenario_dir.parent.parent.glob(f"*/{scenario_dir.name}/*.json"))
            if f.resolve() != Path(args.schema).resolve()
        ]
        if everything
        else [Path(f) for f in filter(None, (args.also or "").split(","))]
    )
    others = {}
    for other in paths:
        also = registry.parse_schema(other.read_bytes(), str(other))
        if also.contract_id != schema.contract_id or also.name != schema.name:
            if everything:
                continue
            raise SystemExit(f"{other} is not a kernel of {schema.name}")
        if everything and not also.kernel.sources:
            continue  # a scenario file without a kernel (exported, not yet answered)
        if everything and not any(w.axes[axis] <= 4 * max(values) for w in also.workloads):
            continue  # a kernel listed for far larger rows only (prefill)
        others[other.stem[:8]] = also

    # a workload can vary more than the row axis (slots, positions, sequences): a row some file lists keeps
    # that file's axes, any other row takes the first workload's with the row axis changed, and a row the
    # contract does not hold that way is left out. Where the files vary other axes with it (Kimi-K3's MLA decode:
    # n_offsets = batch + 1), the first workload's are another shape: a row no file lists is left out
    listed = [*schema.workloads, *(w for o in others.values() for w in o.workloads)]
    axes_of = {}
    for workload in listed:
        axes_of.setdefault(workload.axes[axis], dict(workload.axes))
    together = [a for a in template.axes if a != axis and len({str(w.axes.get(a)) for w in listed}) > 1]
    held = []
    codec = FastKeyCodec.from_contract(contract)
    forced = list(getattr(args, "set", None) or ())
    named = {item.partition("=")[0].strip() for item in forced}
    if bad := sorted(n for n in named if n not in template.axes or n == axis):
        raise SystemExit(
            f"--set names {', '.join(bad)}: the contract's other axes are "
            f"{', '.join(a for a in template.axes if a != axis)}"
        )
    if forced and served_inputs:
        raise SystemExit(
            "--set with --inputs: a captured call's axes are serving's already; give one of them"
        )
    if forced:
        print(
            f"(every row at {'; '.join(forced)}: timings at serving's shape, not the files' points, so no "
            "listing reads them; the stored times are at the files' points)"
        )
    for value in values:
        if value not in axes_of and together and value not in served_inputs and not set(together) <= named:
            print(
                f"({axis}={value} is left out: no file lists it, and {', '.join(together)} vary with {axis}: "
                "time it on serving's inputs (--inputs), set them (--set), or a file that lists it (--also))"
            )
            continue
        axes_of.setdefault(value, {**template.axes, axis: value})
        if forced:
            axes_of[value] = set_axes(axes_of[value], forced)
        try:
            codec.to_fast_key(schema.point(axes_of[value]))  # what building a kernel for the row would raise
            held.append(value)
        except Exception as error:  # noqa: BLE001
            print(f"({axis}={value} is left out: {str(error)[:140]})")
    values = held
    if not values:
        raise SystemExit("none of the requested values is a point of the contract")

    # every requested value is a workload of every kernel here, measured or not: the check is what tells
    unmeasured_fields = {"accuracy": None, "speedup": None, "microseconds": None}
    schema = schema.model_copy(
        update={
            "workloads": tuple(
                template.model_copy(update={"axes": axes_of[v]} | unmeasured_fields) for v in values
            )
        }
    )
    contenders = {}
    bad = 0
    short = 0  # candidate rows out of memory: not measured, not failed
    bench_type = OpBench.for_op(schema.op_type)
    with torch.no_grad():
        bench_type.setup(schema)
        if schema.kernel.sources:  # a schema without a kernel (a new op's exported scenario) has no incumbent
            contenders["incumbent"] = BuiltKernel.build(schema, device)
        for name, also in others.items():
            # another committed kernel of the scenario, at the same rows: is it right where it is not listed?
            try:
                contenders[name] = BuiltKernel.build(
                    also.model_copy(update={"workloads": schema.workloads}), device
                )
            except Exception as error:  # noqa: BLE001 -- e.g. a language this image has no toolchain for
                if not everything:
                    raise
                print(f"(left out {name}: {type(error).__name__}: {str(error)[:120]})")
                continue
            stored_by[name] = {w.axes[axis]: w for w in also.workloads}
        kernel_dirs = [Path(d) for d in str(args.kernel or "").split(",") if d]
        for kernel_dir in kernel_dirs:
            from aklr.core.contract.spec._sources import SourceFile as source_type

            name = "candidate" if len(kernel_dirs) == 1 else f"c:{kernel_dir.name}"
            sources = tuple(
                source_type(path=f.name, content=f.read_text())
                for f in sorted(kernel_dir.glob("*.py"))
                if f.name != "__init__.py"
            )
            update = {"sources": sources, "entry_point": "kernel.py::run", "requires": {}}
            if args.language:
                update["language"] = args.language
            candidate_kernel = schema.kernel.model_copy(update=update)
            # the copy carries the incumbent's cached content hash, and the builder would hand back the
            # incumbent's kernel for it: the candidate has to be hashed from its own sources
            candidate_kernel.__dict__.pop("content_hash", None)
            candidate_schema = schema.model_copy(update={"kernel": candidate_kernel})
            if schema.kernel.sources and candidate_kernel.content_hash == schema.kernel.content_hash:
                if len(kernel_dirs) == 1:
                    raise SystemExit(f"{kernel_dir}'s sources are the incumbent's: nothing to check")
                print(f"({name} is the incumbent's sources: left out)")
                continue
            try:
                contenders[name] = BuiltKernel.build(candidate_schema, device)
            except Exception as error:  # noqa: BLE001 -- one variant of many that does not build is a row
                if len(kernel_dirs) == 1:
                    raise
                print(f"(left out {name}: {type(error).__name__}: {str(error)[:120]})")
                bad += 1
        bench = bench_type(
            args.schema, next(iter(contenders.values())), MeasurementProfile(num_trials=1), device
        )
        baseline_type = type(contract.baseline)
        opponent = BaselineOpponent(f"{baseline_type.__module__}.{baseline_type.__qualname__}")
        # the contenders against the framework's own code: where the baseline says it is that, or asked for
        gate = bool(
            getattr(args, "against_baseline", False) or getattr(contract.baseline, "framework_call", False)
        )
        if not contenders:
            raise SystemExit("the schema has no kernel and no --kernel was given: nothing to check")
        # the starting kernel's margins (a forge run's start_accuracy.json), for a margin that shrank under half
        start, start_from = start_margins(
            getattr(args, "start_accuracy", "") or "",
            [root, Path(args.schema).resolve().parent, *(d.resolve().parent for d in kernel_dirs)],
        )
        if start_from:
            print(f"(the starting kernel's margins: {start_from}; a margin under half of one is named)")
        incumbent = (
            f"incumbent {schema.kernel.language}"
            if schema.kernel.sources
            else "no incumbent (a schema without a kernel)"
        )
        print(f"{schema.contract_id}  {schema.name}  {incumbent} on {torch.cuda.get_device_name(0)}")
        origin = start_name(getattr(args, "start", "") or "", kernel_dirs, bool(schema.kernel.sources))
        if origin:
            print(f"(the start, each contender's gain read against it: {origin})")
        elif sum(map(_candidate, contenders)) > 1:
            print(
                "(no start: the schema has no kernel and no --start was given: a ratio between two candidates is no "
                "gain; --start names the run's start)"
            )
        # the arguments the bench fills: an allocated output's is None there (ContractWorkload.assemble_call)
        handed = frozenset(contract.inputs) | frozenset(contract.required_outputs)
        copied = [line for line, runs in baseline_copies(baseline_type, handed) if runs]
        for line in copied:
            print(
                f"(!) the baseline copies into an argument the bench hands it: {line}: where the call it stands for "
                "writes no such copy, every ratio to the baseline is high by it; read the gain against the start"
            )
        timed = len(contenders) + 1  # and the baseline
        if sum(map(_candidate, contenders)) > 1 and args.repeat < timed:
            print(
                f"(!) {timed} contenders in {max(1, args.repeat)} pass(es) of the clocks: a place later in a pass "
                f"reads slower by up to 5%; --repeat {timed} gives each every place, and two builds of one config "
                "among them (--kernel D,COPY_OF_D) read the spread a sweep's gains have to pass"
            )
        print(
            f"{axis:>9s}  {'contender':10s}{'right':>7s}{'launches':>9s}{'validate us':>12s}{'replay us':>10s}"
            + f"{'ref margin':>12s}{'base margin':>12s}{'worst slice':>16s}"
            + "  kernels of a call"
        )
        mutable = set(getattr(contract, "mutable_inputs", ()) or ())
        caches = cache_bytes(torch.cuda.get_device_properties(device)) if args.cold else 0
        if args.cold:
            print(
                f"(cold: both clocks on copies of the read-only inputs past {args.cold_min_mb} MB, one a call in turn, "
                f"past twice the caches ({caches / 2**20:.0f} MB) and {args.cold_span_gb:g} GiB of addresses; "
                "TB/s is the copied bytes over a call's time, an upper bound where a call reads part of them)"
            )
        if beside_factory is not None:
            print(
                f"(beside {args.beside}: each contender's call in a CUDA graph with the companion on a side stream, "
                "fork, companion, call, join, add, validate's flush before each replay; segment the fork to the add's "
                "end, the median; op the call's kernels' traced time beside the companion, the mean)"
            )
        for value in values:
            served_calls = served_inputs.get(value, [])
            # a captured point keeps all its axes (keys, lengths): its calls are timed at them, not the file's
            # (the workload's own axes only: a point names the scenario's constants too)
            # an axis the capture does not name (one a later version of the contract added, such as the length
            # of a sort it now takes) is the file's at the row
            key = WorkloadKey(
                axes={
                    **{a: v for a, v in axes_of.get(value, {}).items() if a in template.axes},
                    **{a: v for a, v in served_calls[0]["axes"].items() if a in template.axes},
                }
                if served_calls
                else axes_of[value]
            )
            check = OutputCheck(schema, key.axes)
            bounds_at = {
                n: spec.error_bounds[0][1]
                for n, spec in check.workload.schema.tensors().items()
                if spec.error_bounds
            }
            sampler = (
                _Served(
                    InputSampler(schema, key.axes),
                    served_calls,
                    device,
                    _relayer(schema, key.axes, constants),
                )
                if served_calls
                else InputSampler(schema, key.axes)
            )
            note = (
                f"  (served inputs, {len(served_calls)} captured calls; the stored {stored[value].microseconds} us "
                "was timed on the contract's)"
                if served_calls and value in stored and stored[value].microseconds
                else (f"  (served inputs, {len(served_calls)} captured calls)" if served_calls else "")
            )
            if value in stored and stored[value].speedup and not forced:
                note = f"  (stored: speedup {stored[value].speedup}, {stored[value].microseconds} us)"
            elif forced:
                note = "  (at " + ", ".join(f"{n}={axes_of[value][n]}" for n in sorted(named)) + ")"
            rows, bound, cold_fns = {}, {}, {}
            beside_at: dict = {}  # contender -> its concurrent clock's readings, a pass each
            launch = None  # the row's companion, one for every contender
            if beside_factory is not None:
                try:
                    launch = beside_factory({**constants, **key.axes}, device)
                    why = "the companion runs nothing at this row"
                except Exception as error:  # noqa: BLE001 -- the companion's, not a contender's: the other clocks go on
                    why = f"the companion raised {type(error).__name__}: {str(error)[:120]}"
                if launch is None:
                    print(f"{'':9s}  (no concurrent clock at {axis}={value}: {why})")
            cold = None  # this row's copies: {"inputs", "copy_bytes", "copies", "wanted"}
            framework: dict = {}  # trial -> the framework baseline's outputs on that trial's inputs
            # contender -> its rows (the worst trial's a tensor) against the reference, and against the framework
            against_ref: dict = {}
            against_base: dict = {}
            shrank_at: dict = {}  # contender -> its tensors' margins under half the starting kernel's
            framework_note = ""

            def mark(value, name, phase):
                """A contender about to run, in the records: a GPU fault takes the process with the row unwritten,
                and `settle` then names the one it died in (no exception reaches here to say so)."""
                if args.json:
                    label = name if name != "incumbent" else Path(args.schema).stem[:8]
                    with Path(args.json).open("a") as out:
                        out.write(
                            json.dumps(
                                {
                                    "scenario": schema.name,
                                    "row": value,
                                    "axis": axis,
                                    "axes": axes_of[value],
                                    "contender": label,
                                    "running": phase,
                                }
                            )
                            + "\n"
                        )

            for name in ("baseline", *contenders):
                right, fn = "-", None
                span = sorted(stored_by.get(name, {}))
                if span and not getattr(args, "past_range", False) and not span[0] <= value <= span[-1]:
                    # past the rows its file lists a committed kernel can write out of bounds: Kimi-K3's MLA file
                    # of batch 1-2, run at 8 and 16, faulted the GPU at the next launch and took the process
                    rows[name] = (
                        f"UNMEASURED: past the rows its file lists ({span[0]}-{span[-1]}): --past-range runs it",
                    )
                    continue
                mark(value, name, "check")
                try:
                    for trial in range(args.trials):
                        inputs = sampler.draw_group(trial, 1, device)[0]
                        reference_outputs = check.reference([inputs], 0)
                        own = {n: v.clone() if torch.is_tensor(v) else v for n, v in inputs.items()}
                        if name == "baseline":
                            fn = opponent.bind(bench, own, key)
                            if gate and not contract.ranks:
                                theirs = {
                                    n: v.clone() if torch.is_tensor(v) else v for n, v in inputs.items()
                                }
                                call = bench.candidate.call(theirs, key.axes)
                                made = dict(contract.baseline.baseline(**call) or {})
                                torch.cuda.synchronize()
                                framework[trial] = {
                                    n: made[n] if n in made else call.get(n) for n in bounds_at
                                }
                                # the framework's own code against the reference, said beside
                                rows_now = against_framework(
                                    contract,
                                    check.workload.schema,
                                    bounds_at,
                                    framework[trial],
                                    reference_outputs,
                                    "the contract's reference (the framework's baseline)",
                                )
                                against_ref["baseline"] = _worst(against_ref.get("baseline", []), rows_now)
                        else:
                            fn = contenders[name].bind(own, key.axes)
                            produced = fn()
                            # read before the verdict: a contender the check rejects shows how far it is off
                            rows_now = against_framework(
                                contract,
                                check.workload.schema,
                                bounds_at,
                                produced,
                                reference_outputs,
                                "the contract's reference",
                            )
                            against_ref[name] = _worst(against_ref.get(name, []), rows_now)
                            check.verify(reference_outputs, produced, trial)
                            right = "yes"
                            if trial in framework:
                                rows_now = against_framework(
                                    contract,
                                    check.workload.schema,
                                    bounds_at,
                                    produced,
                                    framework[trial],
                                    "the framework's baseline (the op's baseline.py)",
                                )
                                against_base[name] = _worst(against_base.get(name, []), rows_now)
                    launches = kernels_of_a_call(fn)
                    # [4] is for show, cut to 22 characters; [6] keeps the names whole for the served-trace check
                    rows[name] = [
                        right,
                        len(launches),
                        [],
                        [],
                        " ".join(k[:22] for k, _ in launches[:9]),
                        [],
                        [k for k, _ in launches],
                    ]
                    bound[name] = fn
                    if args.cold and cold is None:
                        big = cold_inputs(own, mutable, args.cold_min_mb << 20)
                        nbytes = sum(own[n].numel() * own[n].element_size() for n in big)
                        copies, wanted = cold_copies(
                            nbytes,
                            caches,
                            int(args.cold_span_gb * 2**30),
                            1 + len(contenders),
                            torch.cuda.mem_get_info(device)[0],
                            max(0, args.cold),
                        )
                        cold = {"inputs": big, "copy_bytes": nbytes, "copies": copies, "wanted": wanted}
                        if copies < wanted:
                            print(
                                f"  ({axis}={value}: --cold cut to {copies} copies of {nbytes / 2**30:.2f} GiB from "
                                f"{wanted}: every contender's copies in half the card's free memory; not cold enough)"
                            )
                    if cold and cold["copies"] > 1:
                        # the read-only inputs past the size copied, the rest the contender's own: copy k is
                        # the same call at other addresses
                        for _ in range(cold["copies"] - 1):
                            again = {n: v.clone() if n in cold["inputs"] else v for n, v in own.items()}
                            more = (
                                opponent.bind(bench, again, key)
                                if name == "baseline"
                                else contenders[name].bind(again, key.axes)
                            )
                            cold_fns.setdefault(name, [fn]).append(more)
                    # a sign of life per contender: a batch runner tells a stuck process by a silent log
                    print(f"  .. {axis}={value} {name}", file=sys.stderr, flush=True)
                except Exception as error:  # noqa: BLE001 -- one contender's failure is a row
                    rows[name] = (_failure(error),)
                    cold_fns.pop(name, None)
                    if name == "baseline" and gate:
                        framework_note = f"the framework's baseline cannot run: {_failure(error)}"
                    short += _candidate(name) and unmeasured({"right": rows[name][0]})
                    bad += _candidate(name) and not unmeasured({"right": rows[name][0]})
            # the clocks, every contender in turn, so that a drift of the machine falls on all of them alike, each
            # pass in another order (clock_order)
            for k in range(max(1, args.repeat)):
                for name, fn in clock_order(list(bound.items()), k):
                    if len(rows[name]) == 1:
                        continue
                    mark(value, name, "clock")
                    try:
                        # cold: each call on the next copy, in validate's graph (its flushes kept) as in replay's
                        fns = cold_fns.get(name, [fn])
                        timed = rotating(fns) if len(fns) > 1 else fn
                        rows[name][2].append(contract.baseline.profile(timed) * 1e3)
                        rows[name][3].append(
                            float("nan")
                            if args.no_replay
                            else (
                                replay_us(timed, calls=cold_calls(len(fns)), least=2 * len(fns))
                                if len(fns) > 1
                                else replay_us(fn)
                            )
                        )
                        if launch is not None:  # the concurrent clock, on the same calls, in the same turn
                            try:
                                beside = companion_for(name, launch, args.beside_baseline_only)
                                beside_at.setdefault(name, []).append(beside_us(fns, beside))
                            except Exception as error:  # noqa: BLE001 -- that clock's alone: the others stand
                                print(f"{'':9s}  (no concurrent clock for {name}: {_failure(error)})")
                    except Exception as error:  # noqa: BLE001
                        rows[name] = (_failure(error),)
                        cold_fns.pop(name, None)
                        short += _candidate(name) and unmeasured({"right": rows[name][0]})
                        bad += _candidate(name) and not unmeasured({"right": rows[name][0]})
            base = rows.get("baseline", ())
            if served_families is not None and len(base) > 1:
                # the whole names: cut to 22 characters for show, `_gemm_a16_w16_kernel_B...` and
                # `Cijk_Alik_Bljk_BBS_BH_` matched no family of the trace that ran them (Kimi-K3 vLLM)
                launched = list(dict.fromkeys(chains.family(k) for k in base[6]))
                # an AKLR file whose kernels the trace runs: the op is served, and the baseline is what it replaced
                # (Kimi-K3 SGLang's KDA verify warned at every row for that)
                incumbent = [
                    n
                    for n, r in rows.items()
                    if n != "baseline"
                    and len(r) > 6
                    and any(chains.family(k) in served_families for k in r[6])
                ]
                if launched and not any(f in served_families for f in launched) and not incumbent:
                    print(
                        f"{'':9s}  (!) the baseline launches {' '.join(launched[:4])}, none of which the served trace "
                        "runs: it is not the path serving takes here (a recipe env, another kernel of the op); the "
                        "ratios are not serving's"
                    )
                elif launched and not any(f in served_families for f in launched) and not said_served:
                    said_served = True
                    print(
                        f"{'':9s}  the served trace runs {incumbent[0]}'s kernels, not the baseline's: the op is served "
                        "here, the baseline the path it replaced"
                    )
            to_start, no_start = against_start(rows, origin)
            if no_start:
                print(f"{'':9s}  {no_start}")
            if launch is not None and args.beside_baseline_only and len(base) > 6:
                said = doubled_companion(base[6], launch)
                if said:
                    print(f"{'':9s}  {said}")
            for name, row in rows.items():
                if len(row) == 1:
                    print(f"{value:9d}  {name:10s} {row[0]}")
                    continue
                against = ""
                if name != "baseline" and len(base) > 1:  # the served line is 1.05 on validate's clock
                    against = (
                        f"  = {_mean(base[2]) / _mean(row[2]):.2f}x / {_mean(base[3]) / _mean(row[3]):.2f}x"
                    )
                    against += " the baseline" + (" (its copy in it: high)" if copied else "")
                against += to_start.get(name, "")
                if cold:
                    against += (
                        f"  [{bandwidth_tbs(cold['copy_bytes'], _mean(row[2])):.2f} / "
                        f"{bandwidth_tbs(cold['copy_bytes'], _mean(row[3])):.2f} TB/s]"
                    )
                print(
                    f"{value:9d}  {name:10s}{row[0]:>7s}{row[1]:9d}{_mean(row[2]):12.2f}"
                    + (f"{_mean(row[3]):10.2f}" if not args.no_replay else f"{'-':>10s}")
                    + f"{least_margin(against_ref.get(name)):>12s}{least_margin(against_base.get(name)):>12s}"
                    + f"{worst_slice(against_ref.get(name))[0]:>16s}"
                    + f"  {row[4]}{against}{note if name == 'incumbent' else ''}"
                )
                if beside_at.get(name):
                    alone = _mean(base[2]) / _mean(row[2]) if len(base) > 1 else float("nan")
                    with_companion = companion_for(name, launch, args.beside_baseline_only) is not None
                    print(
                        beside_line(name, beside_at[name], beside_at.get("baseline"), alone, with_companion)
                    )
            if cold:
                print(
                    f"{'':9s}  (cold: {cold['copies']} copies of {', '.join(cold['inputs']) or 'no input'}, "
                    f"{cold['copy_bytes'] / 2**30:.2f} GiB a copy, {cold['copies'] * cold['copy_bytes'] / 2**30:.1f} GiB "
                    "a contender)"
                )
            if gate and contract.ranks:
                why = "it runs on one process: an op of ranks is the forge driver's to check"
                print(f"{'':9s}  (no check against the framework's baseline: {why})")
            elif gate and framework_note:
                print(f"baseline_accuracy: {axis}={value} {framework_note}")
            # the forge driver's names of this case: its key, or in a family the key after its schema's name
            cases = [str(key), f"{schema.name}/{key}"]
            for name in rows:
                for row in against_ref.get(name, []):
                    print(_framework_line(f"{axis}={value} {name}", row, "accuracy"))
                # a row (or a row's head) past the bound where the whole passes: the forge driver's slice gate
                _, worst = worst_slice(against_ref.get(name))
                if worst is not None and worst["slice"]["margin"] < 0:
                    piece, unit = worst["slice"], worst["slice"]["unit"]
                    print(
                        f"slice_mismatch: {axis}={value} {name} {worst['output']}"
                        f"[{', '.join(map(str, piece['at']))}] err {piece['err']:.3g}{unit} against bound "
                        f"{piece['bound']:.3g}{unit}, the worst of {piece['slices']} slices by {piece['by']}"
                    )
                    if _candidate(name):
                        bad += 1
                for row in against_base.get(name, []):
                    print(_framework_line(f"{axis}={value} {name}", row))
                    if _candidate(name) and not row["passed"]:
                        bad += 1
                if start and name != "baseline":
                    shrank_at[name] = shrunk(start, cases, against_ref.get(name))
                    for s in shrank_at[name]:
                        print(
                            f"accuracy_margin: {axis}={value} {name} {s['output']} shrank from {s['start']:.3g} "
                            f"to {s['margin']:.3g}{s['unit']} (under half the starting kernel's)"
                        )
            first = len(records)
            for name, row in rows.items():
                kept = stored_by.get(name, {}).get(value)
                records.append(
                    {
                        "scenario": schema.name,
                        "axis": axis,
                        "row": value,
                        "axes": axes_of[value],
                        "contender": name if name != "incumbent" else Path(args.schema).stem[:8],
                        "right": row[0] if len(row) > 1 else row[0][:160],
                        "launches": row[1] if len(row) > 1 else None,
                        "validate_us": _mean(row[2]) if len(row) > 1 else float("nan"),
                        "replay_us": _mean(row[3]) if len(row) > 1 else float("nan"),
                        # with --cold both clocks are cold; cold_us the replay's, as before
                        "cold_us": _mean(row[3]) if cold and len(row) > 1 else float("nan"),
                        "cold": (
                            cold
                            | {
                                "tbs_validate": bandwidth_tbs(cold["copy_bytes"], _mean(row[2])),
                                "tbs_replay": bandwidth_tbs(cold["copy_bytes"], _mean(row[3])),
                            }
                            if cold and len(row) > 1
                            else None
                        ),
                        "listed": kept.speedup
                        if kept is not None and kept.qualifies(1.05) and not forced
                        else None,
                        # listed with no measurement yet (a row measured and short of the bar does not serve: a gap)
                        "lists": kept is not None
                        and kept.speedup is None
                        and kept.accuracy is None
                        and not forced,
                        "inputs": "served" if served_calls else ("set" if forced else "contract"),
                        "against_reference": against_ref.get(name),
                        "against_baseline": against_base.get(name),
                        **({"shrank": shrank_at.get(name, [])} if start and name != "baseline" else {}),
                        # the concurrent clock (--beside): its means a part, and each pass's reading
                        **(
                            {
                                "beside": {
                                    "companion_fn": args.beside,
                                    # False: the call alone on that clock (--beside-baseline-only)
                                    "with_companion": companion_for(name, launch, args.beside_baseline_only)
                                    is not None,
                                    **{
                                        f"{p}_us": _mean([r[p] for r in beside_at[name]])
                                        for p in ("segment", *BESIDE_PARTS)
                                    },
                                    "readings": beside_at[name],
                                }
                            }
                            if beside_at.get(name)
                            else {}
                        ),
                    }
                )
            if (
                args.json
            ):  # row by row: a kernel run at a row it was not written for can take the process down
                with Path(args.json).open("a") as out:
                    for record in records[first:]:
                        out.write(json.dumps(record) + "\n")
            measured = {name: row for name, row in rows.items() if len(row) > 1}
            if (
                "incumbent" in measured
                and value in stored
                and stored[value].microseconds
                and not served_calls
                and not forced
            ):
                read, kept = _mean(measured["incumbent"][2]), stored[value].microseconds
                if abs(read - kept) > 0.25 * kept:
                    print(
                        f"{'':9s}  (!) the incumbent reads {read:.1f} us on validate against {kept} stored: another "
                        "load on this GPU, or another image; do not use this row"
                    )
            for name in (
                [n for n in measured if _candidate(n)] if args.repeat > 1 and "incumbent" in measured else ()
            ):
                parts = []
                clocks = [
                    (c, measured[name][i], measured["incumbent"][i])
                    for c, i in (("replay", 3), ("validate", 2))
                ]
                clocks += [
                    (f"beside {p}", [r[p] for r in beside_at[name]], [r[p] for r in beside_at["incumbent"]])
                    for p in ("segment", "op")
                    if beside_at.get(name) and beside_at.get("incumbent")
                ]
                for clock, mine, theirs in clocks:
                    if any(v != v for v in mine + theirs):  # no replay time
                        continue
                    lower = sum(a < b for a, b in zip(mine, theirs))
                    parts.append(
                        f"{lower} of {len(mine)} {clock} readings ({min(mine):.2f}-{max(mine):.2f} against "
                        f"{min(theirs):.2f}-{max(theirs):.2f})"
                    )
                print(f"{'':9s}  {name} lower than incumbent in " + ", ".join(parts))
        bench_type.teardown(schema)
    if (
        len(stored_by) > 1 and forced
    ):  # its records read as no listing's evidence: there is no summary to give
        print(
            "(--set: timings at serving's shape only; what the files list is read at their own points, without --set)"
        )
    elif len(stored_by) > 1:
        print_listing(records)
    if args.stress:  # in a process of its own: the kernel tracer loaded here drops a stream's CU mask
        import subprocess

        command = [
            sys.executable,
            "-m",
            "fuse_kernel",
            "stress",
            "--schema",
            str(args.schema),
            "--axis",
            axis,
        ]
        command += ["--rows", ",".join(str(v) for v in values), "--eager", str(args.stress)]
        # the points timed above: --set's, or another file's co-varying axes (Kimi-K3's MLA: n_offsets = batch + 1)
        command += ["--axes", json.dumps({str(v): axes_of[v] for v in values})]
        command += ["--kernel", str(args.kernel)] if args.kernel else []
        command += ["--json", str(args.json)] if args.json else []
        sys.stdout.flush()
        bad += subprocess.run(command, check=False).returncode != 0
    wrong = no_right_kernel(records)
    listed_wrong = sorted({row for row, _, _ in wrong_listed(records)})
    listed_slower = sorted({row for row, _, _, _ in slower_listed(records)})
    print(
        (
            f"OPCHECK_FAILED ({bad} candidate rows)"
            if bad
            else (
                f"OPCHECK_UNMEASURED ({short} candidate rows out of memory: a smaller --cold, or those rows alone)"
                if short
                else "OPCHECK_OK"
            )
        )
        + (f" (no committed kernel right at rows {', '.join(map(str, wrong))})" if wrong else "")
        + (f" (the listed kernel wrong at rows {', '.join(map(str, listed_wrong))})" if listed_wrong else "")
        + (
            f" (the listed kernel slower than the baseline on served inputs at rows {', '.join(map(str, listed_slower))})"
            if listed_slower
            else ""
        )
    )
    return 1 if bad else (2 if short else 0)


# a contender whose calls differ where the incumbent's differ too may not differ this many dB more in a row
SPREAD_DB = 3.0
# a stress run's calls a row beyond --eager, by kind (stress()'s), recorded with each verdict
STRESS_MASKS = (16, 64)
STRESS_CALLS = {"eager": 200, "graph": 100, "16 CUs": 20, "64 CUs": 20, "two streams": 50}


# stress's entries that are no count of calls
_NOT_CALLS = ("wrong", "worst dB", "unwritten", "first diff", "baseline unwritten")


def differing(counts: dict) -> dict:
    """`stress`'s counts of the calls whose bits differed from their set's first, by kind."""
    return {k: n for k, n in counts.items() if k not in _NOT_CALLS and not k.startswith("ms")}


def stress_verdict(counts: dict, incumbent_held: bool, incumbent_db: float | None = None) -> str:
    """A contender's verdict at one row of a stress run (`stress`'s counts): FAIL for a call the contract fails, and
    for bits that differ where the incumbent's held on every call: a race the contract's bound is too wide to see
    (MiniMax-M3.1's DSpark draft attention: the forge's pick at 16 and 48 requests put each request's fifth query row
    at 29.1 dB on some calls, signs flipped, against a 20 dB bound; the skeleton it started from gave the same bits
    every call). Where the incumbent's bits differ too (an atomic sum, MiniMax-M3.1's MoE down projection), FAIL for
    a row SPREAD_DB further apart than the incumbent's worst (`incumbent_db`); else, or with no incumbent, PASS, not
    bitwise."""
    if counts["wrong"]:
        return "FAIL"
    if str(counts.get("baseline unwritten", "")).startswith("the framework's call writes"):
        return "FAIL, leaves unwritten what the framework's call writes"
    if any(differing(counts).values()):
        if incumbent_held:
            return "FAIL, not bitwise where the incumbent was"
        worst = counts.get("worst dB", math.inf)
        if incumbent_db is not None and worst < incumbent_db - SPREAD_DB:
            return f"FAIL, a row {worst:.1f} dB from its first call where the incumbent's were {incumbent_db:.1f}"
        return "PASS, not bitwise"
    return "PASS"


def stress_record(scenario, axis, row, name, incumbent_as, verdict, counts=None, calls=None) -> dict:
    """One stress verdict for `stress --json`: a row (None for a contender that did not build) and contender (the
    incumbent named by its file's first eight characters, as opcheck's records name it), the verdict, the calls
    whose bits differed by kind with the ones of them the contract failed, and the calls made by kind (`calls`:
    what `skeleton check --stress` counts). opcheck's listing passes it by."""
    record = {
        "stress": verdict,
        "scenario": scenario,
        "axis": axis,
        "row": int(row) if row is not None else None,
        "contender": name if name != "incumbent" else incumbent_as,
    }
    if counts is not None:
        record["bits_differ"] = differing(counts)
        record["wrong"] = counts["wrong"]
        worst = counts.get("worst dB", math.inf)
        record["worst_row_db"] = round(worst, 2) if worst != math.inf else None
        for key in ("unwritten", "baseline unwritten", "first diff"):
            if counts.get(key):
                record[key.replace(" ", "_")] = counts[key]
    if calls is not None:
        record["calls"] = dict(calls)
    return record


def stress_summary(scenario, axis, rows, line) -> dict:
    """The end of a `stress --json` run, its last record: the line it printed (STRESS_OK, or STRESS_FAILED and the
    count) and the rows it was asked. A run that hung or timed out leaves its rows' records and no end.
    opcheck's listing passes it by (a stress record)."""
    return {
        "stress": line,
        "summary": True,
        "scenario": scenario,
        "axis": axis,
        "rows": [int(r) for r in rows],
        "opcheck": source_digest(),
    }


def _join_ranks(world: int) -> int:
    """This process's rank of an op's ``world`` ranks, torchrun's process group joined (its TCP store, as vLLM's:
    aiter's IPC buffers take no other)."""
    import torch
    import torch.distributed as dist

    if int(os.environ["WORLD_SIZE"]) != world:
        raise SystemExit(
            f"the op runs on {world} ranks: run `fuse_kernel stress` under torchrun --nproc-per-node {world}"
        )
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", os.environ["RANK"])))
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    return dist.get_rank()


def stress_run(args) -> int:
    """`fuse_kernel stress`: every kernel of --schema and --kernel at each row, in a process without AKLR's kernel
    tracer (which intercepts the queues and drops a stream's CU mask), through the builder.

    An op its ranks call together (its contract's ``ranks``) runs a process a rank, under ``torchrun
    --nproc-per-node <ranks>``: every rank stresses its own call of each input set, the same calls in the same
    order, and the verdict is every rank's (--json: each rank's records name it, rank 0 writes the run's ends). Its
    calls on CU-limited streams and two at once are left out: a group's kernel waits inside itself on its peers'
    workgroups, which must all be resident, and owns its group's buffers (vLLM runs it neither way)."""
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    first = os.environ["RANK"] == "0"  # the process that writes the run's ends
    if getattr(args, "json", ""):
        args.json = str(Path(args.json).resolve())
        # its own first record: a stress run alone names its opcheck too
        if first:
            with Path(args.json).open("a") as out:
                out.write(json.dumps(begun_record(args.schema)) + "\n")
    print(stress_banner(), flush=True)
    import torch

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._input_sampler import InputSampler
    from aklr.core.validation.validators.bench._measure._op_bench import OpBench
    from aklr.core.validation.validators.bench._measure._output_check import OutputCheck

    if "aklr.core.utils.testing" in sys.modules:
        raise SystemExit(
            "the kernel tracer is loaded in this process: a CU-masked stream would not be limited"
        )
    registry = ContractRegistry.default()
    schema = registry.parse_schema(Path(args.schema).read_bytes(), args.schema)
    world = OpBench.ranks(schema)
    rank = _join_ranks(world) if world > 1 else 0
    contract = registry.get(schema.contract_id)
    bench_type = OpBench.for_op(schema.op_type)
    try:  # the framework's call, for what it leaves unwritten; without it, that check is said not done
        bench_type.setup(schema)
        base_note = ""
    except Exception as error:  # noqa: BLE001
        base_note = f"the framework's call not set up: {type(error).__name__}: {str(error)[:120]}"
    who = f"rank {rank}: " if world > 1 else ""
    device = torch.device("cuda", torch.cuda.current_device())
    template = schema.workloads[0]
    listed = {str(w.axes[args.axis]): dict(w.axes) for w in schema.workloads}
    rows = [r for r in args.rows.split(",") if r]
    given = json.loads(args.axes) if getattr(args, "axes", "") else {}
    axes_of = {r: given.get(r) or listed.get(r, {**template.axes, args.axis: int(r)}) for r in rows}
    unmeasured = {"accuracy": None, "speedup": None, "microseconds": None}
    schema = schema.model_copy(
        update={
            "workloads": tuple(template.model_copy(update={"axes": axes_of[r]} | unmeasured) for r in rows)
        }
    )
    contenders = {"incumbent": schema} if schema.kernel.sources else {}
    dirs = [Path(d) for d in str(args.kernel or "").split(",") if d]
    for kernel_dir in dirs:
        from aklr.core.contract.spec._sources import SourceFile

        sources = tuple(
            SourceFile(path=f.name, content=f.read_text())
            for f in sorted(kernel_dir.glob("*.py"))
            if f.name != "__init__.py"
        )
        kernel = schema.kernel.model_copy(
            update={"sources": sources, "entry_point": "kernel.py::run", "requires": {}}
        )
        kernel.__dict__.pop("content_hash", None)
        if schema.kernel.sources and kernel.content_hash == schema.kernel.content_hash:
            continue
        contenders["candidate" if len(dirs) == 1 else f"c:{kernel_dir.name}"] = schema.model_copy(
            update={"kernel": kernel}
        )
    # with candidates, the incumbent's rows count for nothing: one it cannot run (Kimi-K3's kda_in_proj at 8 rows:
    # KeyError, its table had no such row) is what the candidate is for, and failed the stress of a candidate that
    # passed every row
    calls = {"eager": args.eager} | {k: v for k, v in STRESS_CALLS.items() if k != "eager"}
    if world > 1:  # an op of ranks: no CU-limited streams, no two calls at once (stress_run's docstring)
        calls |= {f"{c} CUs": 0 for c in STRESS_MASKS} | {"two streams": 0}
    failed: dict[str, list[str]] = {name: [] for name in contenders}
    unsure: dict[str, list[str]] = {name: [] for name in contenders}
    # the incumbent's (stressed first) least SQNR of a row against its first call, a row: inf where its bits held
    incumbent_db: dict[str, float] = {}

    def note(row, name, verdict, counts=None):
        """--json: one record a row and contender, its verdict and its counts (a delivery's evidence)."""
        if not getattr(args, "json", ""):
            return
        record = stress_record(
            schema.name, args.axis, row, name, Path(args.schema).stem[:8], verdict, counts, calls
        ) | ({"rank": rank} if world > 1 else {})
        with Path(args.json).open("a") as out:
            out.write(json.dumps(record) + "\n")

    with torch.no_grad():
        for name, own_schema in contenders.items():
            try:
                built = BuiltKernel.build(own_schema, device)
            except Exception as error:  # noqa: BLE001
                print(f"{who}stress {name}: NO: does not build: {type(error).__name__}: {str(error)[:150]}")
                note(None, name, f"NO: does not build: {type(error).__name__}: {str(error)[:150]}")
                failed[name].append("build")
                continue
            for r in rows:
                axes = axes_of[r]
                check, sampler = OutputCheck(own_schema, axes), InputSampler(own_schema, axes)
                try:
                    sets, references = [], []
                    base = None
                    for trial in (1000, 1001):
                        group = sampler.draw_group(trial, world, device)
                        inputs = group[rank]
                        references.append(check.reference(group, rank))
                        own = {n: v.clone() if torch.is_tensor(v) else v for n, v in inputs.items()}
                        sets.append(built.bind(own, axes))
                        if base is None and not base_note:
                            theirs = built.call(
                                {n: v.clone() if torch.is_tensor(v) else v for n, v in inputs.items()}, axes
                            )

                            def base(handed, theirs=theirs):
                                # without the contract's output buffers, the call returns its own: handed them, a
                                # call copies its own buffers over their whole length, the tail of its setup's
                                # zeros with them (MiniMax-M3.1's glue front against vLLM's FlyDSL glue)
                                call = theirs if handed else theirs | dict.fromkeys(contract.outputs)
                                return {**call, **dict(contract.baseline.baseline(**call) or {})}

                    counts = stress(
                        sets,
                        lambda k, result, check=check, references=references: check.verify(
                            references[k], result, 0
                        ),
                        device,
                        eager=args.eager,
                        replays=STRESS_CALLS["graph"],
                        masked=STRESS_MASKS if world == 1 else (),
                        masked_calls=STRESS_CALLS["16 CUs"],
                        pairs=STRESS_CALLS["two streams"] if world == 1 else 0,
                        baseline=base,
                    )
                except Exception as error:  # noqa: BLE001 -- a hang shows as the lock's timeout instead
                    print(
                        f"{who}{args.axis}={r} stress {name}: NO: {type(error).__name__}: {str(error)[:150]}"
                    )
                    note(r, name, f"NO: {type(error).__name__}: {str(error)[:150]}")
                    failed[name].append(r)
                    continue
                differ = ", ".join(f"{kind} {n}" for kind, n in differing(counts).items() if n)
                if differ:
                    differ += f" (worst row {counts['worst dB']:.1f} dB from its first call)"
                pace = ", ".join(
                    f"{kind.split(': ')[1]} {n:.2f}" for kind, n in counts.items() if kind.startswith("ms")
                )
                floor = incumbent_db.get(r) if name != "incumbent" else None
                verdict = stress_verdict(counts, floor == math.inf, floor if floor != math.inf else None)
                if name == "incumbent":
                    incumbent_db[r] = counts["worst dB"]
                streams = ", 20 calls on 16 and on 64 CUs, 50 pairs on two streams" if world == 1 else ""
                if base_note:
                    counts["baseline unwritten"] = base_note
                where = "".join(
                    f"; {label}: {counts[key]}"
                    for label, key in (
                        ("left unwritten", "unwritten"),
                        ("against the framework's", "baseline unwritten"),
                        ("first differing", "first diff"),
                    )
                    if counts.get(key)
                )
                print(
                    f"{who}{args.axis}={r} stress {name}: {verdict} ({args.eager} eager, 100 graph replays{streams}; "
                    f"bits differ: {differ or 'none'}; {counts['wrong']} wrong; ms a call, eager with its check: {pace}"
                    f"{where})",
                    flush=True,
                )
                note(r, name, verdict, counts)
                if verdict.startswith("FAIL"):
                    failed[name].append(r)
                elif verdict == "PASS, not bitwise" and "incumbent" not in contenders:
                    unsure[name].append(r)  # no start to hold its differing bits to: a person reads why
    if not base_note:
        try:
            bench_type.teardown(schema)
        except Exception:  # noqa: BLE001 -- the verdicts are in; a teardown that fails changes none
            pass
    judged = [n for n in contenders if _candidate(n)] or list(contenders)
    bad = sum(len(failed[n]) for n in judged)
    doubt = sorted({r for n in judged for r in unsure[n]}, key=int)
    if world > 1:  # every rank's verdict
        import torch.distributed as dist

        each = [None] * world
        dist.all_gather_object(each, (bad, doubt))
        bad = sum(b for b, _ in each)
        doubt = sorted({r for _, d in each for r in d}, key=int)
        dist.destroy_process_group()
        if rank:
            return 1 if bad else (2 if doubt else 0)
    aside = "".join(
        f" ({n} fails at {args.axis}={', '.join(failed[n])}: rows a candidate is for, not counted)"
        for n in contenders
        if n not in judged and failed[n]
    )
    line = (
        f"STRESS_FAILED ({bad})"
        if bad
        else (
            f"STRESS_UNSURE (not bitwise at {args.axis}={', '.join(doubt)}, with no start to hold it to: read why "
            "before it counts)"
            if doubt
            else "STRESS_OK"
        )
    )
    if getattr(args, "json", ""):
        with Path(args.json).open("a") as out:
            out.write(json.dumps(stress_summary(schema.name, args.axis, rows, line)) + "\n")
    print(line + aside)
    return 1 if bad else (2 if doubt else 0)


def _load_served(directory, contract_id: str, axis: str | None, constants: dict | None = None) -> dict:
    """{row value: [captured calls]} of `contract_id` from `directory`: comma-separated sources, each a capture
    directory (capture/sitecustomize.py) or a forge task's served_inputs.pt (forge_task prepare --served-routes /
    --served-hits: the sets its loop timed on), a row's calls those of every source that has the row."""
    if not directory:
        return {}
    out: dict = {}
    for source in filter(None, str(directory).split(",")):
        path = Path(source)
        part = (
            _task_sets(path, axis) if path.is_file() else _captured_calls(path, contract_id, axis, constants)
        )
        for row, calls in part.items():
            out.setdefault(row, []).extend(calls)
    return out


def _task_sets(path: Path, axis: str | None) -> dict:
    """{row value: [calls]} of a forge task's served_inputs.pt ({"inputs": {case id: [sets]}}, a case id the
    workload's axes as name=value pairs), each set a call; a set given a rank each, its first rank's."""
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("served_from") != "measured" and not data.get("maker"):
        # a served set is measured at its own rows: a file from before prepare asked that may hold rows cut or
        # repeated from another count, or drawn to a count interpolated between two (MiniMax-M3.1: 54 experts at 128
        # rows, serving 92-97)
        raise SystemExit(
            f"--inputs {path}: served sets not marked measured at their rows (a file from before forge_task prepare "
            "stopped on unmeasured rows): prepare again with --served-routes / --served-hits measured at these rows"
        )
    out: dict = {}
    for case, sets in (data.get("inputs") or {}).items():
        axes = {n: int(v) for n, v in (pair.split("=") for pair in case.split("#")[0].split(","))}
        row = axes.get(axis) if axis else next(iter(axes.values()))
        for one in sets:
            out.setdefault(row, []).append({"call": one[0] if isinstance(one, list) else one, "axes": axes})
    print(f"served inputs of {path}: rows {sorted(out)} from {sum(len(c) for c in out.values())} sets")
    return out


def _relayer(schema, axes: dict, constants: dict):
    """A call's inputs with the sorted layout of its routes, where the schema takes one (``moe_sorted_routes`` fields
    past topk_ids and topk_weights) and the call does not carry it: a capture made before the contract took the
    framework's sort, laid out as aiter's moe_sorting lays its routes out (forge_task's served sets alike)."""
    import torch
    from forge_task import served

    laid = {}
    for name, spec in schema.inputs.items():
        for _, dist in getattr(spec, "distribution", ()) or ():
            if getattr(dist, "kind", "") == "moe_sorted_routes" and dist.field not in (
                "topk_ids",
                "topk_weights",
            ):
                laid[name] = {"field": dist.field, "block_m": dist.block_m, "experts": dist.experts}
    if not laid:
        return None
    experts_axis = next(iter(laid.values()))["experts"]  # a name, or its value in a narrowed schema
    experts = int(
        experts_axis if isinstance(experts_axis, int) else {**constants, **axes}.get(experts_axis) or 0
    )

    def relay(call: dict, inputs: dict) -> dict:
        if experts <= 0 or all(n in call and call[n] is not None for n in laid):
            return inputs
        if not all(torch.is_tensor(inputs.get(n)) for n in ("topk_ids", "topk_weights")):
            return inputs
        entry = served._with_layout(
            {"topk_ids": inputs["topk_ids"], "topk_weights": inputs["topk_weights"]}, laid, experts
        )
        return {**inputs, **{n: entry[n].to(inputs[n].device, inputs[n].dtype) for n in laid if n in inputs}}

    return relay


def _captured_calls(directory, contract_id: str, axis: str | None, constants: dict | None = None) -> dict:
    """{row value: [captured calls]} of `contract_id` from a capture directory, each row's calls those of its
    commonest full point."""
    import json
    from collections import Counter, defaultdict

    by_point = defaultdict(list)
    held: dict = {}  # records a later call's shared tensors are in
    for path in sorted(Path(directory).glob("*.pt")):
        # mmap: a record's axes are read without its tensors (a capture with weights in it was 726 GB)
        record = records.load(path, cache=held)
        # one contract serves several scenarios of a model (a target's MoE and its draft's): keep the calls whose
        # constant axes are this scenario's
        if record.get("contract") == contract_id and all(
            record["axes"].get(name, value) == value for name, value in (constants or {}).items()
        ):
            by_point[json.dumps(record["axes"], sort_keys=True, default=str)].append(record)
    out = {}
    counts = Counter({point: len(calls) for point, calls in by_point.items()})
    for point, _ in counts.most_common():
        calls = by_point[point]
        axes = calls[0]["axes"]
        row = axes.get(axis) if axis else next(iter(axes.values()))
        if isinstance(row, int) and row not in out:
            out[row] = calls
    print(f"served inputs of {contract_id}: rows {sorted(out)} from {sum(counts.values())} captured calls")
    return out


class _Served:
    """A sampler that hands out captured calls in turn, each tensor on the device, for the names the contract's
    sampler fills (outputs and buffers stay the sampler's)."""

    def __init__(self, sampler, calls, device, relay=None):
        self.sampler, self.calls, self.device, self.relay = sampler, calls, device, relay

    def draw_group(self, trial, n, device):
        import torch

        drawn = self.sampler.draw_group(trial, n, device)
        for i, inputs in enumerate(drawn):
            call = self.calls[(trial + i) % len(self.calls)]["call"]
            for name in inputs:
                if name in call and call[name] is not None:
                    value = call[name]
                    if (
                        torch.is_tensor(value)
                        and torch.is_tensor(inputs[name])
                        and value.shape != inputs[name].shape
                    ):
                        # serving's call is not the contract's: DeepSeek-V4.1's MoE scales padded 36 -> 40 blocks
                        # and laid out 2-D, which the contract's 3-D inter_dim // 32 does not describe
                        raise ValueError(
                            f"served {name} is {tuple(value.shape)}, the contract draws {tuple(inputs[name].shape)}: "
                            "the contract does not describe serving's call at this point"
                        )
                    inputs[name] = value.to(device) if torch.is_tensor(value) else value
            if self.relay is not None:
                inputs.update(self.relay(call, inputs))
        return drawn
