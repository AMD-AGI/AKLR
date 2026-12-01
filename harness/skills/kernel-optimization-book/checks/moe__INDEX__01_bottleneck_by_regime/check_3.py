"""moe/INDEX.md, "Bottleneck by regime", line 60 (E2):

"m 8-64 with 257 experts: 72-576 routes over 257 experts, so most hit experts are read for one or two routes
(estimated); each graph node adds a fixed cost (few_tokens.md section 1). Folding the sort into stage 1 saved
3.5-6.4 us of 39-102 us (E2)."  E2: 39.09-102.04 us per call with a separate sort node, 34.38-95.67 us folded, at
m 8-64 (257 experts, inter 256), per-kernel CUDA-graph timer (Kineto), one run per arm.

Arms:
- "sort folded into stage 1, 2 launches": the delivered kernel of 257 experts, top-9, model dim 6144, inter 256 at
  8-64 tokens (5d5b47d0fbd5c2ba), unchanged.
- "separate aiter sort, 3 launches": e257_sepsort/ in this folder, the same package with one change: stage 1 is
  built with fold=False and aiter's moe_sorting (block 16, which also zeroes `out`) runs before it; stage 1's GEMM
  and stage 2 are the same code.
- At 513 experts, top-11, model dim 4096, inter 512, 88 and 320 tokens: p4A (sort, quantization and zeroing folded
  into stage 1, 2 launches) against p4B (a prologue launch, 3 launches), copies of /shared/ab_kernels/p4A, p4B: two
  different kernels, not one knob (another check measured p4B's prologue alone at the size of the gap).
Rulers: AKLR's (sum of the call's kernel times in a CUDA graph, cache flushed) and the wall time of the call in a
graph (wall.py: reps x [flush, call] captured in one graph, minus the flush-only graph), because AKLR's leaves out
the gap between launches that a graph node adds.
The routes-per-expert estimate is counted from the inputs (a value point).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb  # noqa: E402

META = {"order": "moe__INDEX__01_bottleneck_by_regime", "page": "moe/INDEX.md", "statements": [60]}
E257 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts257_"
        "topk9_inter_dim256/5d5b47d0fbd5c2ba.json")
E513 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_"
        "topk11_inter_dim512/657d1f53cca5f5d9.json")
FOLD = "sort folded into stage 1, 2 launches"
SEP = "separate aiter sort, 3 launches"


def run():
    import torch
    import wall

    points, notes = [], []
    control_done = False
    for impl, tokens, axes, arms_of in (
        (E257, [8, 16, 32, 64], {"model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": 256},
         lambda: (kb.load_impl(E257), kb.load_dir(HERE / "e257_sepsort"))),
        (E513, [88, 320], {"model_dim": 4096, "n_experts": 513, "topk": 11, "inter_dim": 512},
         lambda: (kb.load_dir(HERE / "p4A"), kb.load_dir(HERE / "p4B"))),
    ):
        task = kb.Task(kb.schema_text(impl, workloads=[{"n_tokens": t} for t in tokens]))
        fold, sep = arms_of()
        fl = FOLD if impl == E257 else "p4A: sort+quant+zero folded into stage 1, 2 launches"
        sl = SEP if impl == E257 else "p4B: prologue launch for sort+quant+zero, 3 launches"
        for case in task.cases:
            m = int(kb._case_axes(case)["n_tokens"])
            place = {"op": "fused_moe", **axes, "n_tokens": m}
            for label, k in ((fl, fold), (sl, sep)):
                acc = kb.accuracy(task, k.run, case)["out"]
                notes.append(f"{label} m={m}: snr {acc['snr_db']:.1f} dB")
                assert acc["snr_db"] > 30.0, (label, case, acc)  # the delivered kernels read 40+ dB here
            call = task.kernel_call(case)
            ids = call["topk_ids"].long().flatten()
            counts = torch.bincount(ids, minlength=int(call["w1"].shape[0]))
            hit = counts[counts > 0].float()
            points.append(kb.value(place, [float((hit <= 2).sum() / hit.numel())],
                                   what="share of hit experts read for one or two routes", unit="fraction",
                                   line=60))
            arms = {fl: fold.run, sl: sep.run}
            if not control_done:
                arms[fl + " (again)"] = fold.run
            t = kb.time_kernels(task, case, arms)
            kplace = {**place, "ruler": "kernel time (AKLR)"}
            wplace = {**place, "ruler": "wall time in graph"}
            points.append(kb.point(kplace, t[fl], t[sl], labels=(fl, sl), claim="a", original=impl == E257,
                                   line=60, ruler="kernel time (AKLR)"))
            points.append(kb.value(place, [b - a for a, b in zip(t[fl], t[sl])],
                                   what="time saved by folding the sort (kernel time)", unit="us",
                                   claimed=5.0 if impl == E257 else None, tolerance_pct=30.0,
                                   original=impl == E257, line=60))
            if not control_done:
                points.append(kb.point(place, t[fl], t[fl + " (again)"], labels=(fl, fl + " (again)"),
                                       control=True, line=60, ruler="kernel time (AKLR)"))
                control_done = True
            w = wall.time_wall({fl: lambda c=call: fold.run(**c), sl: lambda c=call: sep.run(**c)})
            w[fl], w[sl] = kb._at_case(w[fl], case), kb._at_case(w[sl], case)
            points.append(kb.point(wplace, w[fl], w[sl], labels=(fl, sl), claim="a", original=impl == E257,
                                   line=60, ruler="wall time in graph"))
            points.append(kb.value(place, [b - a for a, b in zip(w[fl], w[sl])],
                                   what="time saved by folding the sort (wall time in graph)", unit="us",
                                   claimed=5.0 if impl == E257 else None, tolerance_pct=30.0,
                                   original=impl == E257, line=60))
    return {"points": points, "finding": "; ".join(notes)}
