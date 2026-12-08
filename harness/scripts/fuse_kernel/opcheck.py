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
             and the MALL (256 MB on MI355X): K is cut to what passes 1 GiB, and to half the card's free memory
             for every contender's sets together (Kimi-K3's MLA decode at 16 sets of a 9 GiB KV pool, five
             contenders, ran out of memory at 270 GiB).
A contender that runs out of memory is not measured (UNMEASURED), not wrong: it decides no row; a candidate's rows
so ended close the run with OPCHECK_UNMEASURED (exit 2), not OPCHECK_FAILED (exit 1).
A fused kernel should be right, launch fewer kernels, and win on both clocks.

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

import json
import os
import re
import sys
import time
from pathlib import Path

from . import records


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


CACHE_BYTES = (
    1 << 30
)  # four times MI355X's 256 MB MALL: input sets past it find nothing of the last in the caches


def cold_sets(asked: int, nbytes: int, contenders: int, free_bytes: int) -> int:
    """--cold K for inputs of nbytes: no more sets than pass CACHE_BYTES together (one set of 9 GiB is cold by
    itself), and every contender's sets in half the card's free memory."""
    if asked <= 1 or nbytes <= 0:
        return asked
    enough = max(2, -(-CACHE_BYTES // nbytes))
    room = int(free_bytes // 2 // (nbytes * max(1, contenders)))
    return max(1, min(asked, enough, room))


def _nbytes(inputs) -> int:
    import torch

    return sum(v.numel() * v.element_size() for v in inputs.values() if torch.is_tensor(v))


def _failure(error) -> str:
    """A contender's row when it fails: out of memory is a measurement that did not happen, not a wrong kernel."""
    import torch

    text = f"{type(error).__name__}: {str(error)[:150]}"
    if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower():
        torch.cuda.empty_cache()
        return f"UNMEASURED: {text}"
    return f"NO: {text}"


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

    root = Path.cwd()
    if args.json:  # the process changes directory below: a relative path is the caller's
        args.json = str(Path(args.json).resolve())
        with Path(args.json).open("a") as out:  # a run's start: settle reads each run's dead contender apart
            out.write(json.dumps({"opcheck_begun": args.schema}) + "\n")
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
    unmeasured = {"accuracy": None, "speedup": None, "microseconds": None}
    schema = schema.model_copy(
        update={
            "workloads": tuple(template.model_copy(update={"axes": axes_of[v]} | unmeasured) for v in values)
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
            if value in stored and stored[value].speedup and not forced:
                note = f"  (stored: speedup {stored[value].speedup}, {stored[value].microseconds} us)"
            elif forced:
                note = "  (at " + ", ".join(f"{n}={axes_of[value][n]}" for n in sorted(named)) + ")"
            rows, bound, cold_fns, sets = {}, {}, {}, None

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
                        else:
                            fn = contenders[name].bind(own, key.axes)
                            check.verify(reference_outputs, fn(), trial)
                            right = "yes"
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
                    if sets is None:
                        sets = cold_sets(
                            args.cold,
                            _nbytes(inputs),
                            1 + len(contenders),
                            torch.cuda.mem_get_info(device)[0],
                        )
                        if sets < args.cold:
                            print(
                                f"  ({axis}={value}: --cold {args.cold} cut to {sets} input sets of "
                                f"{_nbytes(inputs) / 2**30:.2f} GiB: past the caches, in the card's memory)"
                            )
                    for trial in range(args.trials, args.trials + max(0, sets - 1)):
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
                    rows[name] = (_failure(error),)
                    cold_fns.pop(name, None)
                    short += _candidate(name) and unmeasured({"right": rows[name][0]})
                    bad += _candidate(name) and not unmeasured({"right": rows[name][0]})
            # the clocks, every contender in turn, so that a drift of the machine falls on all of them alike
            for _ in range(max(1, args.repeat)):
                for name, fn in bound.items():
                    if len(rows[name]) == 1:
                        continue
                    mark(value, name, "clock")
                    try:
                        rows[name][2].append(contract.baseline.profile(fn) * 1e3)
                        rows[name][3].append(float("nan") if args.no_replay else replay_us(fn))
                        if args.cold > 1:
                            rows[name][5].append(cold_us(cold_fns.get(name, [fn])))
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
                        "listed": kept.speedup
                        if kept is not None and kept.qualifies(1.05) and not forced
                        else None,
                        # listed with no measurement yet (a row measured and short of the bar does not serve: a gap)
                        "lists": kept is not None
                        and kept.speedup is None
                        and kept.accuracy is None
                        and not forced,
                        "inputs": "served" if served_calls else ("set" if forced else "contract"),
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
    failed: dict[str, list[str]] = {name: [] for name in contenders}
    with torch.no_grad():
        for name, own_schema in contenders.items():
            try:
                built = BuiltKernel.build(own_schema, device)
            except Exception as error:  # noqa: BLE001
                print(f"stress {name}: NO: does not build: {type(error).__name__}: {str(error)[:150]}")
                failed[name].append("build")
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
                    failed[name].append(r)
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
                if counts["wrong"]:
                    failed[name].append(r)
    judged = [n for n in contenders if _candidate(n)] or list(contenders)
    bad = sum(len(failed[n]) for n in judged)
    aside = "".join(
        f" ({n} fails at {args.axis}={', '.join(failed[n])}: rows a candidate is for, not counted)"
        for n in contenders
        if n not in judged and failed[n]
    )
    print(("STRESS_OK" if not bad else f"STRESS_FAILED ({bad})") + aside)
    return 0 if not bad else 1


def _load_served(directory, contract_id: str, axis: str | None, constants: dict | None = None) -> dict:
    """{row value: [captured calls]} of `contract_id` from a capture directory (capture/sitecustomize.py), each row's
    calls those of its commonest full point."""
    if not directory:
        return {}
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
