"""moe/INDEX.md, "Bottleneck by regime", line 59 (E7), on E7's own ruler.

"With 257 experts at inter 256 ... streaming the 23-45 MB of touched weights is 33-46% of the call; with 33 or 65
experts at inter 2048, streaming the 180-321 MB of touched weights is 67-75% of it (E7)". E7: graph wall clock, 1 GiB
flush per call, flush-only graph subtracted; share = (stream of the touched bytes - one empty launch) / call.

check_1 reads the same share on AKLR's ruler (sum of kernel times). Here every arm is read with wall.py (reps x
[flush, call] in one CUDA graph, minus the flush-only graph), paired by round: the delivered call, a Triton
read-only stream of a buffer of the touched experts' bytes (hbm_read.py), and an empty one-workgroup launch.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb  # noqa: E402

META = {"order": "moe__INDEX__01_bottleneck_by_regime", "page": "moe/INDEX.md", "statements": [59]}

D = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
SHAPES = [
    (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/f13fecf15dbe0a9d.json",
     {"model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": 256}, [1, 2, 8], {1: 0.331, 2: 0.463}),
    (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts33_topk9_inter_dim2048/fa7e6f02d24a4982.json",
     {"model_dim": 6144, "n_experts": 33, "topk": 9, "inter_dim": 2048}, [1, 2], {1: 0.71, 2: 0.71}),
    (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts65_topk9_inter_dim2048/d0d05b32522e5cb2.json",
     {"model_dim": 6144, "n_experts": 65, "topk": 9, "inter_dim": 2048}, [1], {1: 0.71}),
]


def run():
    import torch
    import wall
    from hbm_read import reader

    points, notes = [], []
    control_done = False
    empty = wall.empty_launch()
    for impl, axes, tokens, claimed in SHAPES:
        task = kb.Task(kb.schema_text(impl, workloads=[{"n_tokens": t} for t in tokens]))
        kernel = kb.load_impl(impl)
        for case in task.cases:
            m = int(kb._case_axes(case)["n_tokens"])
            place = {"op": "fused_moe", **axes, "n_tokens": m}
            acc = kb.accuracy(task, kernel.run, case)["out"]
            assert acc["snr_db"] > 10.0, (case, acc)
            call = task.kernel_call(case)
            per_expert = sum(call[k].numel() * call[k].element_size() for k in ("w1", "w2", "w1_scale", "w2_scale")
                             ) / int(call["w1"].shape[0])
            touched = int(torch.unique(call["topk_ids"]).numel())
            buf = torch.empty(int(per_expert * touched), dtype=torch.uint8, device="cuda")
            stream = reader(buf)
            arms = {"delivered": lambda c=call: kernel.run(**c), "stream": stream, "empty": empty}
            if not control_done:
                arms["delivered (again)"] = lambda c=call: kernel.run(**c)
            w = {k: kb._at_case(v, case) for k, v in wall.time_wall(arms).items()}
            share = [(s - e) / d for s, e, d in zip(w["stream"], w["empty"], w["delivered"])]
            points.append(kb.value(place, share, what=f"(stream of the touched weights, {touched} experts "
                                   f"{buf.numel() / 1e6:.1f} MB, less one empty launch) over the call, graph wall "
                                   "clock", unit="fraction", claimed=claimed.get(m), original=m in claimed, line=59,
                                   ruler="wall time in graph"))
            points.append(kb.value(place, w["delivered"], what="delivered call, graph wall clock", unit="us",
                                   line=59, ruler="wall time in graph"))
            points.append(kb.value(place, w["empty"], what="empty launch, graph wall clock", unit="us", claimed=1.52,
                                   line=59, ruler="wall time in graph"))
            notes.append(f"m={m} {axes['n_experts']}e: call {sorted(w['delivered'])[8]:.1f} us, stream "
                         f"{sorted(w['stream'])[8]:.1f} us, empty {sorted(w['empty'])[8]:.2f} us")
            if not control_done:
                points.append(kb.point(place, w["delivered"], w["delivered (again)"],
                                       labels=("delivered", "delivered (again)"), control=True, line=59,
                                       ruler="wall time in graph"))
                control_done = True
            del buf
    return {"points": points, "finding": "; ".join(notes)}
