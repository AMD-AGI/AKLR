"""Check a new kernel for an existing AKLR op against the op's reference, its baseline and the kernel it would
replace: is it right, how many kernels does one call launch, and how long does a call take on two clocks.

--schema is a committed kernel of the scenario (the incumbent), or a schema file without a kernel (a new op's
exported scenario: then there is no incumbent); --kernel DIR holds the candidate's kernel.py (entry `run`, AKLR's
kernel rules) and any sibling .py files; --kernel DIR,DIR,... times several variants side by side (named c:<dir>), one
that does not build left out. Without --kernel only the incumbent and the baseline are measured. For each value of the var axis:
  right      the contract's own check of the outputs against its reference (per trial)
  launches   kernels inside one call, under AKLR's kernel tracer in a CUDA graph
  validate   microseconds per call on validate's clock (aklr.core.utils.testing.bench_cudagraph: the kernels'
             traced times, an L2 flush between calls; each launch reads about 4 us at least)
  replay     microseconds per call as 32 calls back to back in a CUDA graph replay (what serving pays per call
             when the caches are warm; a launch costs about 1.6 us)
  cold       with --cold K: the same replay, each call on the next of K input sets, weights included, so that no
             call finds its operands in the caches (what a layer pays in serving, where the other layers' weights
             pass between two of its calls: Kimi-K3's 90 MB KDA in-projection read 24.1 us warm, 28.0 cold, and
             the warm clock picked another tile than the cold one). K x the inputs' bytes has to exceed the L2
             and the MALL (256 MB on MI355X).
A fused kernel should be right, launch fewer kernels, and win on both clocks.

--also FILE[,FILE...] adds other committed kernels of the same scenario as contenders (named by their file's first
eight characters), each at every requested value: a kernel listed for other rows is often right at a row nothing
is listed for.

`--also all` takes every kernel file of the scenario, in every language the image can build, that lists a row
within four times the largest requested, and
the run ends with what the workload lists miss: rows nothing is listed for where a committed kernel is right and
1.05 times the baseline, and rows whose listed kernel another committed kernel beats by 5% in a replay without
losing on validate's clock.
--stress N stresses every contender that was right, at each row, on two fresh input sets: N eager calls
alternating the sets with torch.empty prefilled with random bytes, 100 CUDA graph replays, 20 calls each on streams
limited to 16 and to 64 CUs, and 50 pairs on two streams at once; every output bitwise against its set's first
call, and a call that differs checked against the contract (a kernel with a hand-off between workgroups, a split
fold or tags in scratch has to pass it; a hang shows as the lock's timeout). Run it in a process of its own.
--json FILE appends one record per row and contender (`fuse_kernel listing FILE...` prints the same summary over
several runs). --rows takes ranges: 1-16,24,32.

--repeat N reads both clocks N times, every contender in turn, prints the means and how often the candidate was
the lower of the pair: a margin smaller than the spread between readings is not a result (a one-launch MoE kernel
led its incumbent by 0.1-0.25 us with 0.3 us between readings). Compare numbers of this tool with each other
only: its replay clock has read up to 1 us below a hand-written replay loop of the same kernel. A row whose
incumbent reads more than a quarter off its stored microseconds is flagged: another load on the GPU, or another
image than the one the file was measured in.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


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


def cold_us(fns, replays=200, budget_s=2.0):
    """`replay_us` with each call bound to the next of `fns` (one per input set) in turn: calls that find no
    operand in the caches."""
    turn = [0]

    def call():
        fn = fns[turn[0] % len(fns)]
        turn[0] += 1
        return fn()

    return replay_us(
        call, calls=max(32, 2 * len(fns)), replays=replays, budget_s=budget_s, least=2 * len(fns)
    )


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


def masked_stream(device, cus: int):
    """A stream whose kernels run on `cus` of the GPU's CUs, spread evenly over them
    (hipExtStreamCreateWithCUMask)."""
    import ctypes

    import torch

    total = torch.cuda.get_device_properties(device).multi_processor_count
    words = (ctypes.c_uint32 * ((total + 31) // 32))()
    for i in range(min(cus, total)):
        j = i * total // cus
        words[j // 32] |= 1 << (j % 32)
    handle = ctypes.c_void_p()
    code = _hip().hipExtStreamCreateWithCUMask(ctypes.byref(handle), len(words), words)
    if code:
        raise RuntimeError(f"hipExtStreamCreateWithCUMask returned {code}")
    return torch.cuda.ExternalStream(handle.value, device=device)


def stress(fns, verify, device, eager=200, replays=100, masked=(16, 64), masked_calls=20, pairs=50) -> dict:
    """A kernel's calls on two input sets, each output bitwise against its set's first call: `eager` calls
    alternating the sets, every torch.empty prefilled with random bytes (what scratch a call finds dirty);
    `replays` CUDA graph replays, the outputs set to NaN before each and torch.empty filled with 0xA5 inside
    the graph; calls on streams limited to `masked` CUs (a hand-off that waits on a workgroup not yet
    resident hangs or reads stale words there); `pairs` times the two sets at once on two streams. A call
    whose bits differ is checked against the contract: `wrong` counts the ones it fails. torch.empty_like
    and Tensor.new_empty are not prefilled."""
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
    clean = [[t.clone() for t in _outputs(result)] for result in first]
    counts = {"eager": 0, "graph": 0, "two streams": 0, "wrong": 0} | {f"{c} CUs": 0 for c in masked}

    def tally(kind, k, result):
        if _bitwise(_outputs(result), clean[k]):
            return
        counts[kind] += 1
        try:
            verify(k, result)
        except Exception:  # noqa: BLE001 -- the contract's verdict on the differing call
            counts["wrong"] += 1

    torch.empty = dirty_empty
    try:
        began = time.perf_counter()
        for i in range(eager):
            result = fns[i % 2]()
            torch.cuda.synchronize()
            tally("eager", i % 2, result)
        counts["ms a call: all CUs"] = 1e3 * (time.perf_counter() - began) / max(1, eager)
        graphs, holders = [], []
        for fn in fns:
            fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                holders.append(fn())
            graphs.append(graph)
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
    return counts


def _candidate(name: str) -> bool:
    """Whether a contender is one of --kernel's directories, not a committed file or the baseline."""
    return name == "candidate" or name.startswith("c:")


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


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
    rows = {}
    for record in records:
        rows.setdefault(record["row"], []).append(record)
    for row, found in rows.items():
        if any(r.get("inputs") == "served" for r in found):
            rows[row] = [r for r in found if r.get("inputs") == "served"]
    gaps, better = [], []
    for row in sorted(rows):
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


def no_right_kernel(records) -> list[int]:
    """Rows where committed kernels were timed and none is right: only the baseline can serve there (a kernel that
    reads its shapes from a scenario it was not written for: Qwen3.8's MoE re-aimed at 2560/768, wrong or refused
    at every row). A listing that misses nothing there still needs a kernel."""
    rows: dict[int, list[bool]] = {}
    for r in records:
        if r["contender"] != "baseline" and not _candidate(r["contender"]):
            rows.setdefault(r["row"], []).append(r.get("right") == "yes")
    return sorted(row for row, right in rows.items() if not any(right))


def print_listing(records) -> None:
    gaps, better = listing(records)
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
    if not gaps and not better:
        print(
            "the workload lists miss nothing at these rows"
            + (" where a committed kernel is right" if wrong else "")
        )


def run(args) -> int:

    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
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
    if getattr(args, "served_trace", ""):  # the kernels the served step runs, to check the baseline against
        from op_census import trace as op_trace

        steps = op_trace.analyse(op_trace.load_events(args.served_trace), args.served_trace).steps
        served_families = {chains.family(n) for st in steps for n, _ in chains._kernels(st)}

    root = Path.cwd()
    if args.json:  # the process changes directory below: a relative path is the caller's
        args.json = str(Path(args.json).resolve())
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
    axis = args.axis or (next(iter(template.axes)) if len(template.axes) == 1 else "n_tokens")
    constants = {
        name: spec.value
        for name, spec in (schema.axes or {}).items()
        if getattr(spec, "value", None) is not None
    }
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
    # contract does not hold that way is left out
    axes_of = {}
    for workload in [*schema.workloads, *(w for o in others.values() for w in o.workloads)]:
        axes_of.setdefault(workload.axes[axis], dict(workload.axes))
    held = []
    codec = FastKeyCodec.from_contract(contract)
    for value in values:
        axes_of.setdefault(value, {**template.axes, axis: value})
        try:
            codec.to_fast_key(schema.point(axes_of[value]))  # what building a kernel for the row would raise
            held.append(value)
        except Exception as error:  # noqa: BLE001
            print(f"({axis}={value} is left out: {str(error)[:140]})")
    values = held
    if not values:
        raise SystemExit("none of the requested values is a point of the contract")

    # every requested value is a workload of every kernel here, measured or not: the check is what tells
    unmeasured = {"accuracy": None, "speedup": None, "microseconds": None}
    schema = schema.model_copy(
        update={
            "workloads": tuple(template.model_copy(update={"axes": axes_of[v]} | unmeasured) for v in values)
        }
    )
    contenders = {}
    bad = 0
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
        if not contenders:
            raise SystemExit("the schema has no kernel and no --kernel was given: nothing to check")
        incumbent = (
            f"incumbent {schema.kernel.language}"
            if schema.kernel.sources
            else "no incumbent (a schema without a kernel)"
        )
        print(f"{schema.contract_id}  {schema.name}  {incumbent} on {torch.cuda.get_device_name(0)}")
        print(
            f"{axis:>9s}  {'contender':10s}{'right':>7s}{'launches':>9s}{'validate us':>12s}{'replay us':>10s}"
            + (f"{'cold us':>9s}" if args.cold > 1 else "")
            + "  kernels of a call"
        )
        for value in values:
            served_calls = served_inputs.get(value, [])
            # a captured point keeps all its axes (keys, lengths): its calls are timed at them, not the file's
            # (the workload's own axes only: a point names the scenario's constants too)
            key = WorkloadKey(
                axes={a: v for a, v in served_calls[0]["axes"].items() if a in template.axes}
                if served_calls
                else axes_of[value]
            )
            check = OutputCheck(schema, key.axes)
            sampler = (
                _Served(InputSampler(schema, key.axes), served_calls, device)
                if served_calls
                else InputSampler(schema, key.axes)
            )
            note = (
                f"  (served inputs, {len(served_calls)} captured calls; the stored {stored[value].microseconds} us "
                "was timed on the contract's)"
                if served_calls and value in stored and stored[value].microseconds
                else (f"  (served inputs, {len(served_calls)} captured calls)" if served_calls else "")
            )
            if value in stored and stored[value].speedup:
                note = f"  (stored: speedup {stored[value].speedup}, {stored[value].microseconds} us)"
            rows, bound, cold_fns = {}, {}, {}
            for name in ("baseline", *contenders):
                right, fn = "-", None
                try:
                    for trial in range(args.trials):
                        inputs = sampler.draw_group(trial, 1, device)[0]
                        reference_outputs = check.reference([inputs], 0)
                        own = {n: v.clone() if torch.is_tensor(v) else v for n, v in inputs.items()}
                        if name == "baseline":
                            fn = opponent.bind(bench, own, key)
                        else:
                            fn = contenders[name].bind(own, key.axes)
                            check.verify(reference_outputs, fn(), trial)
                            right = "yes"
                    launches = kernels_of_a_call(fn)
                    rows[name] = [right, len(launches), [], [], " ".join(k[:22] for k, _ in launches[:9]), []]
                    bound[name] = fn
                    for trial in range(args.trials, args.trials + max(0, args.cold - 1)):
                        inputs = sampler.draw_group(trial, 1, device)[0]
                        own = {n: v.clone() if torch.is_tensor(v) else v for n, v in inputs.items()}
                        more = (
                            opponent.bind(bench, own, key)
                            if name == "baseline"
                            else contenders[name].bind(own, key.axes)
                        )
                        cold_fns.setdefault(name, [fn]).append(more)
                    # a sign of life per contender: a batch runner tells a stuck process by a silent log
                    print(f"  .. {axis}={value} {name}", file=sys.stderr, flush=True)
                except Exception as error:  # noqa: BLE001 -- one contender's failure is a row
                    rows[name] = (f"NO: {type(error).__name__}: {str(error)[:150]}",)
                    bad += _candidate(name)
            # the clocks, every contender in turn, so that a drift of the machine falls on all of them alike
            for _ in range(max(1, args.repeat)):
                for name, fn in bound.items():
                    if len(rows[name]) == 1:
                        continue
                    try:
                        rows[name][2].append(contract.baseline.profile(fn) * 1e3)
                        rows[name][3].append(float("nan") if args.no_replay else replay_us(fn))
                        if args.cold > 1:
                            rows[name][5].append(cold_us(cold_fns.get(name, [fn])))
                    except Exception as error:  # noqa: BLE001
                        rows[name] = (f"NO: {type(error).__name__}: {str(error)[:150]}",)
                        bad += _candidate(name)
            base = rows.get("baseline", ())
            if served_families is not None and len(base) > 1:
                launched = [chains.family(k) for k in base[4].split()]
                if launched and not any(f in served_families for f in launched):
                    print(
                        f"{'':9s}  (!) the baseline launches {' '.join(launched[:4])}, none of which the served trace "
                        "runs: it is not the path serving takes here (a recipe env, another kernel of the op); the "
                        "ratios are not serving's"
                    )
            for name, row in rows.items():
                if len(row) == 1:
                    print(f"{value:9d}  {name:10s} {row[0]}")
                    continue
                against = ""
                cold = args.cold > 1 and row[5]
                if name != "baseline" and len(base) > 1:  # the served line is 1.05 on validate's clock
                    against = (
                        f"  = {_mean(base[2]) / _mean(row[2]):.2f}x / {_mean(base[3]) / _mean(row[3]):.2f}x"
                    )
                    against += f" / {_mean(base[5]) / _mean(row[5]):.2f}x" if cold and base[5] else ""
                    against += " the baseline"
                print(
                    f"{value:9d}  {name:10s}{row[0]:>7s}{row[1]:9d}{_mean(row[2]):12.2f}"
                    + (f"{_mean(row[3]):10.2f}" if not args.no_replay else f"{'-':>10s}")
                    + (f"{_mean(row[5]):9.2f}" if cold else ("" if args.cold <= 1 else f"{'-':>9s}"))
                    + f"  {row[4]}{against}{note if name == 'incumbent' else ''}"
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
                        "cold_us": _mean(row[5]) if len(row) > 1 and row[5] else float("nan"),
                        "listed": kept.speedup if kept is not None and kept.qualifies(1.05) else None,
                        "inputs": "served" if served_calls else "contract",
                    }
                )
            if (
                args.json
            ):  # row by row: a kernel run at a row it was not written for can take the process down
                import json

                with Path(args.json).open("a") as out:
                    for record in records[first:]:
                        out.write(json.dumps(record) + "\n")
            measured = {name: row for name, row in rows.items() if len(row) > 1}
            if (
                "incumbent" in measured
                and value in stored
                and stored[value].microseconds
                and not served_calls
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
                for clock, column in (("replay", 3), ("validate", 2)):
                    mine, theirs = measured[name][column], measured["incumbent"][column]
                    if any(v != v for v in mine + theirs):  # no replay time
                        continue
                    lower = sum(a < b for a, b in zip(mine, theirs))
                    parts.append(
                        f"{lower} of {len(mine)} {clock} readings ({min(mine):.2f}-{max(mine):.2f} against "
                        f"{min(theirs):.2f}-{max(theirs):.2f})"
                    )
                print(f"{'':9s}  {name} lower than incumbent in " + ", ".join(parts))
        bench_type.teardown(schema)
    if len(stored_by) > 1:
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
        command += ["--kernel", str(args.kernel)] if args.kernel else []
        sys.stdout.flush()
        bad += subprocess.run(command, check=False).returncode != 0
    wrong = no_right_kernel(records)
    print(
        ("OPCHECK_OK" if not bad else f"OPCHECK_FAILED ({bad} candidate rows)")
        + (f" (no committed kernel right at rows {', '.join(map(str, wrong))})" if wrong else "")
    )
    return 0 if not bad else 1


def stress_run(args) -> int:
    """`fuse_kernel stress`: every kernel of --schema and --kernel at each row, in a process without AKLR's kernel
    tracer (which intercepts the queues and drops a stream's CU mask), through the builder."""
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    import torch

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._input_sampler import InputSampler
    from aklr.core.validation.validators.bench._measure._output_check import OutputCheck

    if "aklr.core.utils.testing" in sys.modules:
        raise SystemExit(
            "the kernel tracer is loaded in this process: a CU-masked stream would not be limited"
        )
    registry = ContractRegistry.default()
    schema = registry.parse_schema(Path(args.schema).read_bytes(), args.schema)
    device = torch.device("cuda", torch.cuda.current_device())
    template = schema.workloads[0]
    listed = {str(w.axes[args.axis]): dict(w.axes) for w in schema.workloads}
    rows = [r for r in args.rows.split(",") if r]
    axes_of = {r: listed.get(r, {**template.axes, args.axis: int(r)}) for r in rows}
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
    bad = 0
    with torch.no_grad():
        for name, own_schema in contenders.items():
            try:
                built = BuiltKernel.build(own_schema, device)
            except Exception as error:  # noqa: BLE001
                print(f"stress {name}: NO: does not build: {type(error).__name__}: {str(error)[:150]}")
                bad += 1
                continue
            for r in rows:
                axes = axes_of[r]
                check, sampler = OutputCheck(own_schema, axes), InputSampler(own_schema, axes)
                try:
                    sets, references = [], []
                    for trial in (1000, 1001):
                        inputs = sampler.draw_group(trial, 1, device)[0]
                        references.append(check.reference([inputs], 0))
                        own = {n: v.clone() if torch.is_tensor(v) else v for n, v in inputs.items()}
                        sets.append(built.bind(own, axes))
                    counts = stress(
                        sets,
                        lambda k, result, check=check, references=references: check.verify(
                            references[k], result, 0
                        ),
                        device,
                        eager=args.eager,
                    )
                except Exception as error:  # noqa: BLE001 -- a hang shows as the lock's timeout instead
                    print(f"{args.axis}={r} stress {name}: NO: {type(error).__name__}: {str(error)[:150]}")
                    bad += 1
                    continue
                differ = ", ".join(
                    f"{kind} {n}"
                    for kind, n in counts.items()
                    if kind != "wrong" and not kind.startswith("ms") and n
                )
                pace = ", ".join(
                    f"{kind.split(': ')[1]} {n:.2f}" for kind, n in counts.items() if kind.startswith("ms")
                )
                verdict = "FAIL" if counts["wrong"] else ("PASS" if not differ else "PASS, not bitwise")
                print(
                    f"{args.axis}={r} stress {name}: {verdict} ({args.eager} eager, 100 graph replays, 20 calls on 16 "
                    f"and on 64 CUs, 50 pairs on two streams; bits differ: {differ or 'none'}; {counts['wrong']} wrong; "
                    f"ms a call, eager with its check: {pace})",
                    flush=True,
                )
                bad += bool(counts["wrong"])
    print("STRESS_OK" if not bad else f"STRESS_FAILED ({bad})")
    return 0 if not bad else 1


def _load_served(directory, contract_id: str, axis: str | None, constants: dict | None = None) -> dict:
    """{row value: [captured calls]} of `contract_id` from a capture directory (capture/sitecustomize.py), each row's
    calls those of its commonest full point."""
    if not directory:
        return {}
    import json
    from collections import Counter, defaultdict

    import torch

    by_point = defaultdict(list)
    for path in sorted(Path(directory).glob("*.pt")):
        # mmap: a record's axes are read without its tensors (a capture with weights in it was 726 GB)
        _import_for_records()
        record = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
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

    def __init__(self, sampler, calls, device):
        self.sampler, self.calls, self.device = sampler, calls, device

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
        return drawn


def _import_for_records() -> None:
    """A captured record pickles the framework's enums (aiter's ActivationType, QuantType): import aiter before
    loading one. In opcheck it comes after AKLR's kernel tracer, which has to load first."""
    try:
        import aiter  # noqa: F401
    except ImportError:
        pass
