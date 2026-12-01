"""moe/grouped_measurement.md, section 2, line 83 (evidence E5):

  "Graph replay hides host enqueue, not kernel boundaries. On a MoE path at 64 and 128 tokens per call, one extra
   small kernel on the dependency chain still cost a full launch on every call under graph replay
   (`grouped_sorted_tokens.md` §7). Measure launch-count changes on the scoring bench, in the mode the deployment
   runs."

E5: launching a MoE sorting kernel once more cost +2.29 us at 64 tokens and +2.41 us at 128 (GLM-5.2 a4w4 MoE
decode, aiter fork, MoE decode score under graph replay). That kernel is not here; the relation is a general one,
measured here on a delivered a4w4 (mxfp4) fused MoE (6144 model dim, 257 experts, top-9, inter 256), at
n_tokens 4, 64, 128, 1024, 4096.

Arms, all on the same tensors, one stream, in one CUDA graph:
  * "fused MoE (delivered)"                     the delivered kernel's run
  * "+ one extra moe_sorting launch"            the same, then aiter.fused_moe.moe_sorting on the same topk ids
  * "+ one extra 1-element kernel"              the same, then a 1-element in-place add on the output (x += 0)

Two rulers:
  * kbcheck's (AKLR's scoring ruler): the sum of the call's kernel durations in a graph replay, flushes taken out.
    It does NOT count the gaps between kernels.
  * a graph wall ruler built here: 20 calls (each after an L2 flush) captured in one CUDA graph, the replay timed
    with CUDA events, divided by 20; read per arm in shuffled order, one kb.quiet() block per round, inside
    kb.card(). The flush is in every arm alike, so the difference between arms is the extra launch's wall cost.
"""
import random
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__02_2_lock_the_deployment_s_operating_point",
        "page": "moe/grouped_measurement.md", "statements": [83]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/f13fecf15dbe0a9d.json")
TOKENS = [4, 64, 128, 1024, 4096]
CLAIMED = {64: 2.29, 128: 2.41}
BASE, SORT, TINY = "fused MoE (delivered)", "+ one extra moe_sorting launch", "+ one extra 1-element kernel"
SHAPE = {"op": "fused_moe", "model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": 256}


def wall_arms(task, arms, rounds=16, calls=20, seed=0):
    """Graph wall time per call, microseconds, paired by round (see the docstring)."""
    import torch
    from aklr.core.utils.testing import flush_l2_cache

    out = {name: [] for name in arms}
    with kb.card():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graphs = {}
        with torch.cuda.stream(stream):
            for name, fn in arms.items():
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    for _ in range(calls):
                        flush_l2_cache()
                        fn()
                graphs[name] = g
            torch.cuda.synchronize()
            for index in range(-1, rounds):
                with kb.quiet():
                    for name in random.Random(f"{seed}:{index}").sample(list(arms), k=len(arms)):
                        g = graphs[name]
                        g.replay()  # warm
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record(stream)
                        for _ in range(5):
                            g.replay()
                        end.record(stream)
                        end.synchronize()
                        if index >= 0:
                            out[name].append(start.elapsed_time(end) * 1000.0 / (5 * calls))
        del graphs
    return out


def run():
    import torch
    from aiter.fused_moe import moe_sorting

    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    kernel = kb.load_impl(TEMPLATE)
    notes = []
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        place = {**SHAPE, "n_tokens": t}
        acc = kb.accuracy(task, kernel.run, case)
        notes.append(f"{case}: delivered SNR {acc['out'].get('snr_db'):.1f} dB")
        call = task.kernel_call(case)
        ids, weights, out = call["topk_ids"], call["topk_weights"], call["out"]

        def base():
            kernel.run(**call)

        def with_sort():
            kernel.run(**call)
            moe_sorting(ids, weights, 257, 6144, torch.bfloat16)

        def with_tiny():
            kernel.run(**call)
            out.view(-1)[:1].add_(0)

        arms = {BASE: base, SORT: with_sort, TINY: with_tiny, BASE + " (again)": base}
        k = kb.time_arms(task, arms)
        k = {name: kb._at_case(v, case) for name, v in k.items()}
        points.append(kb.point({**place, "ruler": "kernel-time sum"}, k[BASE], k[BASE + " (again)"],
                               labels=(BASE, BASE + " (again)"), control=True, line=83))
        for extra in (SORT, TINY):
            points.append(kb.point({**place, "ruler": "kernel-time sum"}, k[BASE], k[extra],
                                   labels=(BASE, extra), claim="a", original=t in CLAIMED, line=83))
            diff = kb._at_case([b - a for a, b in zip(k[BASE], k[extra])], case)
            points.append(kb.value({**place, "ruler": "kernel-time sum"}, diff,
                                   what=f"extra cost of '{extra}', us", claimed=CLAIMED.get(t),
                                   original=t in CLAIMED, line=83))
        w = wall_arms(task, arms)
        w = {name: kb._at_case(v, case) for name, v in w.items()}
        points.append(kb.point({**place, "ruler": "graph wall per call"}, w[BASE], w[BASE + " (again)"],
                               labels=(BASE, BASE + " (again)"), control=True, line=83))
        for extra in (SORT, TINY):
            points.append(kb.point({**place, "ruler": "graph wall per call"}, w[BASE], w[extra],
                                   labels=(BASE, extra), claim="a", original=t in CLAIMED, line=83))
            diff = kb._at_case([b - a for a, b in zip(w[BASE], w[extra])], case)
            points.append(kb.value({**place, "ruler": "graph wall per call"}, diff,
                                   what=f"extra cost of '{extra}', us", claimed=CLAIMED.get(t),
                                   original=t in CLAIMED, line=83))
        summary = {r: {n: round(statistics.median(v), 2) for n, v in d.items()} for r, d in (("kernel", k), ("wall", w))}
        notes.append(f"{case}: {summary}")
    return {"points": points, "notes": notes,
            "finding": "the extra launch's cost on the kernel-time ruler and on graph wall time, per n_tokens"}


if __name__ == "__main__":
    import json
    print(json.dumps({p["place"]["n_tokens"]: None for p in run()["points"]}))
