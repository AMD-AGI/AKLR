"""attention/grid_dispatch.md, section 7, line 141 (evidence E19):
"Running two batch-disjoint chunks concurrently, with bytes, slots and workgroup count identical, made the dK/dV
body 13-32% slower (min and average kernel time) and the B=4 wall 2.0% slower ... Keep one slice live per XCD; do
not overlap chunks on separate streams to "fill" the machine."

The FlyDSL gpt-oss backward of E19 is not on this machine; the relation is measured on aiter's CK backward
(chunks.py): the batch split in two disjoint halves, 'serial' (one stream) against 'two streams' (fork/join,
two parallel graph branches). Two rulers:
  - kbcheck's (sum of the kernels' times per call, cache flushed): the analogue of E19's per-kernel body time;
  - a wall ruler built here: a CUDA graph of n x (L2 flush; call) replayed between two events, minus the same
    graph without the call, divided by n; arms interleaved per round in shuffled order, under kb.card/kb.quiet.
    This is the analogue of E19's wall (the B=4 cell)."""
import os, random, sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch
import chunks

META = {"order": "attention__grid_dispatch__07_7_the_first_order_term_is_live_batch_kv_",
        "page": "attention/grid_dispatch.md", "statements": [141]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (B, Hq, Hkv, S, D, original); per-chunk grid ~ B/2 * Hq * S/128 q tiles against 256 CUs. D = 128: aiter's
# prebuilt v3 varlen kernels (E19's D = 64 needs a CK build of minutes on this stack)
PLACES = [(4, 64, 8, 8192, 128, True),   # E19's B, heads and S: each chunk alone fills the machine many times
          (4, 64, 8, 2048, 128, False),
          (2, 16, 2, 2048, 128, False),  # one chunk ~ 256 q tiles: about one wave
          (2, 8, 8, 1024, 128, False),   # one chunk ~ 64 q tiles: underfills 256 CUs
          (2, 4, 1, 512, 128, False)]    # one chunk ~ 16 q tiles

def _flush_fn():
    from aklr.core.utils.testing import flush_l2_cache
    return flush_l2_cache


def wall_rounds(arms, rounds=16, budget_ms=40.0):
    flush = _flush_fn()
    names = list(arms)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with kb.card(), torch.cuda.stream(stream):
        for fn in arms.values():
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); [ (flush(), arms[names[0]]()) for _ in range(5)]; e.record(); torch.cuda.synchronize()
        n = max(2, int(budget_ms / max(s.elapsed_time(e) / 5, 1e-3)))
        for name in names + ["__flush"]:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(n):
                    flush()
                    if name != "__flush":
                        arms[name]()
            graphs[name] = g
        torch.cuda.synchronize()
        out = {name: [] for name in names}
        for index in range(-1, rounds):
            with kb.quiet():
                order = random.Random(f"wall:{index}").sample(names, k=len(names))
                ms = {}
                for name in order + ["__flush"]:
                    graphs[name].replay()  # warm replay
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); graphs[name].replay(); b.record(); torch.cuda.synchronize()
                    ms[name] = a.elapsed_time(b)
                if index >= 0:
                    for name in names:
                        out[name].append((ms[name] - ms["__flush"]) / n * 1000.0)
    del graphs
    return out


def run():
    task = kb.Task.of_file(CLOCK)
    points = []
    notes = []
    for (B, Hq, Hkv, S, D, original) in PLACES:
        arms = chunks.make(B, Hq, Hkv, S, D)
        arms["zero"](); arms["serial"](); torch.cuda.synchronize(); ref = arms["grads"]()
        arms["zero"](); arms["two_streams"](); torch.cuda.synchronize()
        snr = min(chunks.snr(x, y) for x, y in zip(arms["grads"](), ref))
        assert snr > 60, snr  # same kernels, same inputs: only dQ's fp32 atomic order differs
        del ref
        place = {"op": "attention_bwd", "B": B, "chunks": 2, "Hq": Hq, "Hkv": Hkv, "S": S, "D": D, "causal": True,
                 "kernel": "aiter CK fmha v3 varlen bwd", "q_tiles_per_chunk": B // 2 * Hq * S // 128}
        arm_fns = {"serial": arms["serial"], "two_streams": arms["two_streams"]}
        if (B, S) == (4, 2048):
            arm_fns["serial_again"] = arms["serial"]
        t = kb.time_arms(task, arm_fns, rounds=16)
        points.append(kb.point(dict(place, ruler="sum of kernel times"), t["serial"], t["two_streams"],
                               labels=("two chunks serial, one stream", "two chunks concurrent, two streams"),
                               claim="a", original=original, line=141))
        if "serial_again" in t:
            points.append(kb.point(dict(place, ruler="sum of kernel times"), t["serial"], t["serial_again"],
                                   labels=("two chunks serial", "two chunks serial (same arm)"),
                                   control=True, line=141))
        w = wall_rounds({"serial": arms["serial"], "two_streams": arms["two_streams"]})
        points.append(kb.point(dict(place, ruler="graph wall, events"), w["serial"], w["two_streams"],
                               labels=("two chunks serial, one stream", "two chunks concurrent, two streams"),
                               claim="a", original=original, line=141))
        notes.append(f"B{B} Hq{Hq} Hkv{Hkv} S{S}: concurrent vs serial snr {snr:.0f} dB")
        del arms
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
