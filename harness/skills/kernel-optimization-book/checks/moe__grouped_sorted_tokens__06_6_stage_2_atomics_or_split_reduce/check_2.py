"""moe/grouped_sorted_tokens.md §6, line 238 (E23, E36), the routes-per-token axis at a fixed inter dim:
"Count the local routes per token before choosing. With all 16 of a token's routes local ... the atomic stage 2 made
the whole MoE 31-42% slower than split + reduce (E23). With about 2 local routes per token ... the atomic stage 2
took 110 / 125-127 [us against 123 / 153 for fp8 route rows plus a reduce] (E36)."

E23 (16 local) and E36 (2 local) also differ in inter dim (384 against 3072), so check_1 cannot tell routes per
token from inter dim. Here the EP kernel (4d6d7e10, ./ep) runs at inter 3072 with 448 and 896 of the 896
experts local (8, 16 local routes per token under the uniform routing of AKLR's inputs), stage 2's epilogue
swapped as in check_1 (arms.py). AKLR's baseline does not build at these expert counts (aiter's CK module
fails to compile), so the gate is agreement with the delivered EP plan's output (arms.race).
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import arms

META = {"order": "moe__grouped_sorted_tokens__06_6_stage_2_atomics_or_split_reduce",
        "page": "moe/grouped_sorted_tokens.md", "statements": [238]}


def run():
    points = []
    for local, tokens in ((448, [2732]), (896, [2732, 16384])):
        task = arms.task(arms.EP, tokens, axes={"n_experts": local})
        for case in task.cases:
            t = int(case.split("=")[1])
            place = {"op": "fused_moe", "model_dim": 3584, "n_experts": local, "global_experts": 896, "topk": 16,
                     "inter_dim": 3072, "n_tokens": t, "local_routes_per_token": 16 * local // 896}
            claim = "b" if local == 896 else None  # the statement: with all 16 local, split + reduce wins
            a = {"atomic": ("ep", None), "atomic_plain": ("ep", "atomic_plain"), "reduce": ("ep", "reduce"),
                 "fp8": ("ep", "fp8")}
            points += arms.race(task, case, a, place,
                                [("atomic", "fp8", claim), ("atomic_plain", "fp8", claim),
                                 ("atomic_plain", "reduce", claim)], line=238,
                                control="atomic" if (local, t) == (448, 2732) else None)
        del task
    return {"points": points,
            "finding": "whole-call time of the EP SiTUv2 MoE at inter 3072 with 4, 8, 16 local routes per token, "
                       "stage 2 atomic against route rows + reduce"}
