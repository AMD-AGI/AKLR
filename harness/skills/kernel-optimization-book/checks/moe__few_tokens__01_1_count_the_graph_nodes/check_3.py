"""moe/few_tokens.md, section "1. Count the graph nodes".

line 46: "A call of the source took 39.1-102.0 us with three nodes and 34.4-95.7 us with its fold switched on at these
sizes (field, E1)."   (E1: 8 tokens 39.086 vs 34.376 us, 16 53.201 vs 49.683, 32 84.284 vs 79.193, 64 102.04 vs 95.673)
line 53: "Removing the sort node saved 3.5-6.4 us per call, 6-12% of the call ... (E1)."

Arms (257 experts, top-9, dim 6144, inter 256), both built from the delivered kernel 5d5b47d0fbd5c2ba:
  fold on, 2 nodes   : fold_on/  = the delivered source with tokens 4, 128, 256, 512 added to its served set
  fold off, 3 nodes  : fold_off/ = aiter's mxfp4_moe_sort (BM 16, zeroes out) + stage 1 compiled with fold=False
                       reading the sort's results (one-line fix in g1_fold.py: `_r = 0`) + the same stage 2
Places: tokens 8, 16, 32, 64 (the evidence's) and 4, 128, 256, 512 (outside the served range: the folded head
rebuilds the sort of M*9 items in every workgroup, so its cost grows with M while the saved node is ~fixed).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__few_tokens__01_1_count_the_graph_nodes", "page": "moe/few_tokens.md", "statements": [46, 53]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json")
TOKENS = (4, 8, 16, 32, 64, 128, 256, 512)


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    on = kb.load_dir(HERE / "fold_on").run
    off = kb.load_dir(HERE / "fold_off").run
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        place = {"op": "fused_moe", "n_tokens": t, "n_experts": 257, "topk": 9, "model_dim": 6144, "inter_dim": 256}
        for label, k in (("on", on), ("off", off)):
            acc = kb.accuracy(task, k, case)["out"]
            notes.append(f"{case} fold {label} snr {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] > 40 and acc["nonfinite_match"], (case, label, acc)
        arms = {"on": on, "off": off}
        if t == 8:
            arms["on_b"] = on
        times = kb.time_kernels(task, case, arms)
        if t == 8:
            points.append(kb.point(place, times["on"], times["on_b"],
                                   labels=("fold on, 2 nodes", "fold on, 2 nodes (same arm)"), control=True, line=46))
        inside = 8 <= t <= 64
        points.append(kb.point(place, times["on"], times["off"],
                               labels=("sort folded into stage 1, 2 nodes", "aiter sort + stage 1 + stage 2, 3 nodes"),
                               claim="a" if inside else None, original=inside, line=46))
        saved = [b - a for a, b in zip(times["on"], times["off"])]
        points.append(kb.value(place, kb._at_case(saved, case), what="saving of the fold: 3 nodes - 2 nodes, paired",
                               line=53, original=inside))
    return {"points": points, "notes": notes,
            "finding": "fold on (2 nodes) vs fold off (3 nodes) of the same kernel at 4-512 tokens"}
