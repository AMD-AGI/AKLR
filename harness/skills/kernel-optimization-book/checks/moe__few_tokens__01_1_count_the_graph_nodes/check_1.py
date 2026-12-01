"""moe/few_tokens.md, section "1. Count the graph nodes".

line 46: "A call of the source took 39.1-102.0 us with three nodes and 34.4-95.7 us with its fold switched on at these
sizes (field, E1)."
line 53: "Removing the sort node saved 3.5-6.4 us per call, 6-12% of the call ... (E1). Remeasured, the node itself
cost 3.9-6.0 us at 8-64 tokens on the timer ... (E12)."

"The source" (three nodes, fold off) has no copy here, and the delivered builder's fold=False stage 1 does not
compile with inline quantization. Arms, all at 257 experts, top-9, dim 6144, inter 256, tokens 8/16/32/64:
  folded, 2 nodes    : the delivered kernel 5d5b47d0fbd5c2ba (sort folded into stage 1, zeroing too)
  sort + folded, 3   : the same kernel with aiter's mxfp4_moe_sort launched in front (sort_front/, E12's arm)
  aiter, 3 nodes     : AKLR's baseline (aiter's mxfp4_moe_sort + aiter FlyDSL stage 1 + stage 2)
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import statistics
import kbcheck as kb

META = {"order": "moe__few_tokens__01_1_count_the_graph_nodes", "page": "moe/few_tokens.md", "statements": [46, 53]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json")
E1 = {8: (39.086, 34.376), 16: (53.201, 49.683), 32: (84.284, 79.193), 64: (102.04, 95.673)}


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in (8, 16, 32, 64)]))
    folded = kb.load_impl(TEMPLATE).run
    front = kb.load_dir(HERE / "sort_front").run
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        place = {"op": "fused_moe", "n_tokens": t, "n_experts": 257, "topk": 9, "model_dim": 6144, "inter_dim": 256}
        for label, k in (("folded", folded), ("sort_front", front)):
            acc = kb.accuracy(task, k, case)["out"]
            notes.append(f"{case} {label} snr {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] > 35 and acc["nonfinite_match"], (case, label, acc)
        times = kb.time_kernels(task, case, {"folded": folded, "folded_b": folded, "sort_front": front},
                                baseline=True)
        points.append(kb.point(place, times["folded"], times["folded_b"],
                               labels=("folded, 2 nodes", "folded, 2 nodes (same arm)"), control=True, line=53))
        points.append(kb.point(place, times["folded"], times["sort_front"],
                               labels=("folded, 2 nodes", "aiter sort + folded, 3 nodes"), claim="a",
                               original=True, line=53))
        diff = [s - f for s, f in zip(times["sort_front"], times["folded"])]
        points.append(kb.value(place, kb._at_case(diff, case), what="sort node cost: (sort + folded) - folded, paired",
                               claimed=None, line=53))
        points.append(kb.value(place, times["folded"], what="call time, folded 2-node kernel", claimed=E1[t][1],
                               original=True, line=46))
        points.append(kb.value(place, times["sort_front"], what="call time, sort + folded (3 nodes)", claimed=None,
                               line=46))
        points.append(kb.value(place, times["baseline"], what="call time, aiter 3-node baseline", claimed=None,
                               line=46))
        points.append(kb.point(place, times["folded"], times["baseline"],
                               labels=("folded, 2 nodes", "aiter sort + stage1 + stage2, 3 nodes"), claim="a",
                               line=46))
        notes.append(f"{case} median folded {statistics.median(times['folded']):.2f} sort_front "
                     f"{statistics.median(times['sort_front']):.2f} aiter {statistics.median(times['baseline']):.2f} "
                     f"node {statistics.median(diff):.2f}")
    return {"points": points, "notes": notes,
            "finding": "sort node in front of the folded kernel vs folded alone, and the folded kernel vs aiter's "
                       "3-node pipeline, at 8-64 tokens"}
