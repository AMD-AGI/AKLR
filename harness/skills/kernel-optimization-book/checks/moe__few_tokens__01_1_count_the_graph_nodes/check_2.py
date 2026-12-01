"""moe/few_tokens.md, section "1. Count the graph nodes".

line 48: "On the per-kernel CUDA-graph timer ... a node that did almost no work still read about 4 us: a fully
empty kernel timed in place of a dense GEMM read 4.21 us at m = 8 (E2), and an add + RMSNorm kernel ... read
3.93-4.04 us at 1-256 rows of 6144 (E3)."
line 53: "... the node itself cost 3.9-6.0 us at 8-64 tokens on the timer ... (E12)."

Measured here on AKLR's graph timer (kbcheck): a node that does almost no work (a fill of one int32), two such
nodes, and aiter's MXFP4 routing sort (mxfp4_moe_sort, BM 16, zeroing the bf16 output as in the fused MoE) alone at
tokens 1-4096 for 257 experts top-9 dim 6144 and at the p4 shape (513 experts, top-11, dim 4096).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__few_tokens__01_1_count_the_graph_nodes", "page": "moe/few_tokens.md", "statements": [48, 53]}
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json")
SORTS = [(257, 9, 6144, t) for t in (1, 8, 16, 64, 256, 1024, 4096)] + [(513, 11, 4096, t) for t in (8, 88, 320)]


def run():
    import torch
    from aiter.fused_moe import _adaptive_moe_sort

    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": 8}]))  # its clock only
    tiny = torch.zeros(1, dtype=torch.int32, device="cuda")
    tiny2 = torch.zeros(1, dtype=torch.int32, device="cuda")
    arms = {"one tiny node": lambda: tiny.fill_(1),
            "one tiny node (same arm)": lambda: tiny.fill_(1),
            "two tiny nodes": lambda: (tiny.fill_(1), tiny2.fill_(2))}
    g = torch.Generator(device="cpu").manual_seed(0)
    for ne, k, dim, t in SORTS:
        ids = torch.stack([torch.randperm(ne - 1 if ne == 257 else ne, generator=g)[:k] for _ in range(t)])
        ids = ids.to(torch.int32).cuda()
        w = torch.rand(t, k, generator=g).cuda()
        out = torch.empty(t, dim, dtype=torch.bfloat16, device="cuda")
        arms[f"sort {ne} {k} {dim} {t}"] = (lambda ids=ids, w=w, out=out, ne=ne, k=k, dim=dim:
                                           _adaptive_moe_sort(ids, w, ne, k, 16, dim, atomic=True, output=out))
    times = kb.time_arms(task, arms)
    tiny_place = {"op": "graph node", "work": "fill of one int32 (torch)"}
    points.append(kb.point(tiny_place, times["one tiny node"], times["one tiny node (same arm)"],
                           labels=("one tiny node", "one tiny node (same arm)"), control=True, line=48))
    points.append(kb.value(tiny_place, times["one tiny node"], what="time of one node that does almost no work",
                           claimed=4.0, original=False, line=48))
    points.append(kb.value(tiny_place, times["two tiny nodes"], what="time of two such nodes in one call",
                           claimed=8.0, line=48))
    for ne, k, dim, t in SORTS:
        place = {"op": "moe_sort (aiter mxfp4_moe_sort, BM 16, zeroes out)", "n_tokens": t, "n_experts": ne,
                 "topk": k, "model_dim": dim}
        inside = ne == 257 and 8 <= t <= 64
        points.append(kb.value(place, times[f"sort {ne} {k} {dim} {t}"], what="sort node alone",
                               claimed=5.0 if inside else None, tolerance_pct=20.0, original=inside, line=53))
    return {"points": points,
            "finding": "the floor of a near-empty graph node and the cost of aiter's MXFP4 sort node by tokens"}
