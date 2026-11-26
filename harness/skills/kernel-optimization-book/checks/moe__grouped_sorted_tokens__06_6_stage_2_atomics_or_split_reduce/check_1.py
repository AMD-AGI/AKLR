"""moe/grouped_sorted_tokens.md §6, line 238 (E23, E36):
"Count the local routes per token before choosing. With all 16 of a token's routes local (TP, 896 experts, 9-16k
tokens), the atomic stage 2 made the whole MoE 31-42% slower than split + reduce (field, E23). With about 2 local
routes per token (EP8, 112 of 896 experts local, 893 and 2732 tokens), fp8 route rows plus a reduce kernel took
123 / 153 us where the atomic stage 2 took 110 / 125-127 (field, E36)."

Arms: the delivered SiTUv2 kernels (TP a4476f79, EP 4d6d7e10; copies under ./tp2, ./ep) with only stage 2's epilogue
swapped (arms.py): atomic bf16 adds into out, bf16 route rows + moe_reduce, MXFP8 route rows + moe_reduce. The
ruler is the whole MoE call (sort, quant, stage 1, stage 2, reduce), as E23; E36 read stage 2 + reduce alone.
This file: the EP original place (893, 2732) and the token axis at each routes-per-token (TP 893 / 2732, EP 16384);
the TP original place (9397, 16384) has no correct atomic arm here (see run()).
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import arms

META = {"order": "moe__grouped_sorted_tokens__06_6_stage_2_atomics_or_split_reduce",
        "page": "moe/grouped_sorted_tokens.md", "statements": [238]}


def place(kind, tokens):
    if kind == "tp":
        return {"op": "fused_moe", "model_dim": 3584, "n_experts": 896, "global_experts": 896, "topk": 16,
                "inter_dim": 384, "n_tokens": tokens, "local_routes_per_token": 16}
    return {"op": "fused_moe", "model_dim": 3584, "n_experts": 112, "global_experts": 896, "topk": 16,
            "inter_dim": 3072, "n_tokens": tokens, "local_routes_per_token": 2}


def run():
    points = []
    # TP, 16 local routes per token: the statement says split + reduce wins. All three arms on a4476f79's sources
    # and plan (./tp2; delivered for 893..2732). The original place (9397, 16384 tokens) is not here: there every
    # non-delivered plan tried (cd34c815's and a4476f79's tuned plans with stage 2 swapped, one generic plan on the
    # EP sources) faulted the GPU or left non-finite rows, so no correct atomic arm exists at that place.
    task = arms.task(arms.TP, [893, 2732])
    for case in task.cases:
        t = int(case.split("=")[1])
        a = {"fp8": ("tp2", "fp8"), "atomic": ("tp2", "atomic"), "reduce": ("tp2", "reduce")}
        points += arms.race(task, case, a, place("tp", t), [("fp8", "atomic", "a"), ("reduce", "atomic", "a")],
                            line=238, original=False, control="atomic" if t == 2732 else None)
    # EP, ~2 local routes per token: the statement says the atomic stage 2 wins
    task = arms.task(arms.EP, [893, 2732, 16384])
    for case in task.cases:
        t = int(case.split("=")[1])
        a = {"atomic": ("ep", None), "atomic_plain": ("ep", "atomic_plain"), "reduce": ("ep", "reduce"),
             "fp8": ("ep", "fp8")}
        points += arms.race(task, case, a, place("ep", t),
                            [("atomic", "fp8", "a"), ("atomic_plain", "fp8", "a"), ("atomic_plain", "reduce", "a")],
                            line=238, original=t in (893, 2732), baseline_gate=True)
    return {"points": points,
            "finding": "whole-call time of the delivered SiTUv2 MoE with stage 2's epilogue swapped, TP (16 local "
                       "routes, inter 384) and EP (2 local routes, inter 3072) across token counts"}
