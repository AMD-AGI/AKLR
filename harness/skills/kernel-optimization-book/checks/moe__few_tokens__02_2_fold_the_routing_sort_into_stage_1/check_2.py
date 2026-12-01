"""moe/few_tokens.md, section "2. Fold the routing sort into stage 1", lines 72 and 82 (E1, E4, E5), past the
delivered range: does folding the routing sort into stage 1 still beat the 3-node pipeline (and aiter) at 1024 and
2048 tokens, where every stage-1 workgroup rebuilds the sort of tokens*9 = 9216 / 18432 items in LDS?
Arms as in check_1.py: fold_on/ (the delivered sources, token whitelist removed, M_CONST = tokens) and fold_off/
(fold=False, fed by aiter.fused_moe.moe_sorting with 16-row blocks), and aiter's fused_moe baseline.
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__few_tokens__02_2_fold_the_routing_sort_into_stage_1", "page": "moe/few_tokens.md",
        "statements": [72, 82]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json")
TOKENS = [1024, 2048]
FOLD = "folded, sort rebuilt per stage-1 workgroup, 2 nodes"
NOFOLD = "aiter moe_sorting + stage 1 + stage 2, 3 nodes"
AITER = "aiter fused_moe (sort + 2 stages)"
MIN_SNR_DB = 40.0  # both arms read 47.6-47.7 dB against aiter here


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": m} for m in TOKENS]))
    folded = kb.load_dir(os.path.join(HERE, "fold_on"))
    nofold = kb.load_dir(os.path.join(HERE, "fold_off"))
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, kernel in (("fold", folded), ("nofold", nofold)):
            snr = kb.accuracy(task, kernel.run, case)["out"]["snr_db"]
            if not snr >= MIN_SNR_DB:
                raise RuntimeError(f"{case} {label}: SNR {snr:.1f} dB under {MIN_SNR_DB}")
        arms = {"fold": folded.run, "nofold": nofold.run}
        if m == 1024:
            arms["fold_again"] = folded.run
        t = kb.time_kernels(task, case, arms, baseline=True)
        place = {"op": "fused_moe", "n_tokens": m, "n_experts": 257, "topk": 9, "model_dim": 6144, "inter_dim": 256}
        points.append(kb.point(place, t["fold"], t["nofold"], labels=(FOLD, NOFOLD), claim="a", line=72))
        points.append(kb.point(place, t["fold"], t["baseline"], labels=(FOLD, AITER), claim="a", line=82))
        points.append(kb.point(place, t["nofold"], t["baseline"], labels=(NOFOLD, AITER), line=72))
        if m == 1024:
            points.append(kb.point(place, t["fold"], t["fold_again"], labels=(FOLD, FOLD + " (again)"),
                                   control=True, line=72))
    return {"points": points, "finding": "folded vs 3-node vs aiter at 1024 and 2048 tokens"}
