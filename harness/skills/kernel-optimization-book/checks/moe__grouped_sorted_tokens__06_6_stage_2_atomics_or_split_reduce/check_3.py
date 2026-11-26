"""moe/grouped_sorted_tokens.md §6, line 253 (no evidence cited):
"Atomics are not bit-reproducible; gate on a tolerance against an independent reference ... an op whose output must
be bitwise reproducible cannot [use atomics]."

On the delivered SiTUv2 kernels (arms.py) at one place each: the same inputs, eight calls of each stage-2 form, and
the number of output elements that differ from the first call's output, bit for bit. A value per (arm, place). The
statement holds if the atomic form differs between calls and the route-rows + reduce forms (fixed-order sum) never do.
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import arms

META = {"order": "moe__grouped_sorted_tokens__06_6_stage_2_atomics_or_split_reduce",
        "page": "moe/grouped_sorted_tokens.md", "statements": [253]}
CALLS = 8


def differing(task, case, kind, epilog):
    import torch

    run = arms.make_run(kind, epilog)
    with kb.card():
        call = task.kernel_call(case)
        outs = []
        for _ in range(CALLS + 1):
            call["out"].fill_(float("nan"))
            run(**call)
            torch.cuda.synchronize()
            outs.append(call["out"].view(torch.int16).clone())
    first = outs[1]  # the first call is a warm-up (see arms.outputs)
    return [float((o != first).sum()) for o in outs[2:]], first.numel()


def run():
    points = []
    for kind, template, tokens, local in (("tp2", arms.TP, 2732, 16), ("ep", arms.EP, 2732, 2)):
        task = arms.task(template, [tokens])
        case = task.cases[0]
        place = {"op": "fused_moe", "model_dim": 3584, "topk": 16, "inter_dim": 384 if kind == "tp2" else 3072,
                 "n_experts": 896 if kind == "tp2" else 112, "global_experts": 896, "n_tokens": tokens,
                 "local_routes_per_token": local}
        for epilog in ("atomic", "reduce", "fp8"):
            counts, total = differing(task, case, kind, epilog)
            print(kind, case, epilog, counts, "of", total, flush=True)
            points.append(kb.value(dict(place, stage2=arms.LABELS[epilog]), counts, unit="elements",
                                   what=f"output elements (of {total}) differing bitwise from another call on the "
                                        f"same inputs, {arms.label(kind, epilog)}",
                                   claimed=None, line=253))
    return {"points": points,
            "finding": "bitwise run-to-run differences of the MoE output per stage-2 form, same inputs"}
