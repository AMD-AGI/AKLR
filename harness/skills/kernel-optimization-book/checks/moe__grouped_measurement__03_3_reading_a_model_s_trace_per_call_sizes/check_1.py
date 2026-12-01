"""moe/grouped_measurement.md §3, line 102 (E7, E8):
"A running model's trace carries contention. (field, E7) The median of one profiled training step read 4-8% low
from overlap with other work, and (field, E8) the long-tail calls were the ones overlapping collectives. Compare
with a bench using the minimum or the calls without overlap."

The training trace (gpt-oss-20b, Primus-Turbo fork, NCCL) is not on this machine. The general relation is measured
here instead: a delivered fused_moe kernel's per-call duration, as a trace reads it, alone and while an HBM copy
(a stand-in for a collective's copy kernels) runs on a second stream.

Ruler: the statement is about a trace's per-call durations, not the graph ruler, so the check builds that ruler:
inside kbcheck's card()/quiet() (pad and worker stopped), each call is bracketed by HIP events on its own stream,
after a 512 MiB L2/MALL flush; the overlapped arm first starts a copy sized ~3x the kernel's alone time on a
second stream (it waits on the flush), then launches the kernel. The arms of a round are read in shuffled order,
24 rounds. The graph ruler (kb.time_kernels) of the kernel alone is read too, as the bench anchor.
"""
import random
import statistics
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__03_3_reading_a_model_s_trace_per_call_sizes",
        "page": "moe/grouped_measurement.md", "statements": [102]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096"
            "_n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
TOKENS = [64, 2048, 16384]
ROUNDS = 24
COPY_MIB = {64: 320, 2048: 1160, 16384: 2190}


def event_readings(torch, kernel, call, rounds, copy_bytes):
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    n = copy_bytes // 2
    src = torch.empty(n, dtype=torch.uint8, device="cuda")
    dst = torch.empty(n, dtype=torch.uint8, device="cuda")
    m = max(1 << 20, n // 10)  # a copy ~1/10 as long: it overlaps only the start of the call
    out = {"alone": [], "alone_again": [], "overlapped": [], "partial": []}

    def one(arm):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        flush.zero_()
        if arm == "overlapped":
            side.wait_stream(main)
            with torch.cuda.stream(side):
                dst.copy_(src)
        elif arm == "partial":
            side.wait_stream(main)
            with torch.cuda.stream(side):
                dst[:m].copy_(src[:m])
        start.record(main)
        kernel.run(**call)
        end.record(main)
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000.0

    with kb.card():
        for _ in range(3):
            for arm in out:
                one(arm)
        for r in range(-1, rounds):
            with kb.quiet():
                for arm in random.Random(f"ev:{r}").sample(list(out), k=len(out)):
                    t = one(arm)
                    if r >= 0:
                        out[arm].append(t)
    return out


def run():
    import torch
    points = []
    kernel = kb.load_impl(TEMPLATE)
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    notes = []
    for case in task.cases:
        tokens = int(float(case.split("=")[1]))
        acc = kb.accuracy(task, kernel.run, case)
        place = {"op": "fused_moe", "n_tokens": tokens, "model_dim": 4096, "n_experts": 32, "topk": 2,
                 "inter_dim": 4096}
        graph = kb.time_kernels(task, case, {"delivered": kernel.run}, rounds=16)["delivered"]
        call = task.kernel_call(case)
        alone_us = statistics.median(graph)
        copy_bytes = COPY_MIB[tokens] << 20  # ~3x the kernel's graph time at ~5 TB/s read+write
        ev = event_readings(torch, kernel, call, ROUNDS, copy_bytes)
        ev = {k: kb._at_case(v, case) for k, v in ev.items()}
        points.append(kb.point(place, ev["alone"], ev["alone_again"], labels=("alone, events", "alone again, events"),
                               control=True, line=102))
        points.append(kb.point({**place, "overlap": f"hbm copy {copy_bytes >> 20} MiB on 2nd stream"},
                               ev["alone"], ev["overlapped"],
                               labels=("call alone (event ruler)", "call overlapping an HBM copy (event ruler)"),
                               claim="a", line=102))
        points.append(kb.point({**place, "overlap": f"hbm copy {copy_bytes // 10 >> 20} MiB on 2nd stream (covers ~1/3)"},
                               ev["alone"], ev["partial"],
                               labels=("call alone (event ruler)", "call partly overlapping a short HBM copy (event ruler)"),
                               claim="a", line=102))
        a = list(ev["alone"])
        points.append(kb.value({**place, "ruler": "events, alone"}, kb._at_case([statistics.median(a) / min(a)], case),
                               what="median/min of the calls alone (clean bench)", unit="ratio", line=102))
        # a trace mixing 1 overlapped call in 4: the median vs the min, and who is in the tail (> 1.3x median)
        mixed = [(t, False) for t in a] + [(t, True) for t in list(ev["overlapped"])[: len(a) // 3]]
        times = [t for t, _ in mixed]
        med = statistics.median(times)
        tail = [o for t, o in mixed if t > 1.3 * med]
        points.append(kb.value({**place, "ruler": "events, 1 in 4 calls overlapped"},
                               kb._at_case([med / min(times)], case),
                               what="median/min of a mixed trace (1 call in 4 overlapping a copy)", unit="ratio",
                               line=102))
        points.append(kb.value({**place, "ruler": "events, 1 in 4 calls overlapped"},
                               kb._at_case([sum(tail) / len(tail) if tail else float("nan")], case),
                               what="share of tail calls (>1.3x median) that overlapped the copy", unit="fraction",
                               line=102))
        points.append(kb.value({**place, "ruler": "graph (kbcheck)"}, graph, what="graph-ruler time alone",
                               line=102))
        notes.append(f"n_tokens={tokens}: snr {acc}, graph {alone_us:.1f} us, events alone "
                     f"{statistics.median(a):.1f} us, overlapped {statistics.median(ev['overlapped']):.1f} us, "
                     f"tail {len(tail)} calls, {sum(tail)} overlapped")
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"]))
