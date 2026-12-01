"""moe/grouped_workflow.md §8, line 202 (E7): "A one-geometry benchmark overfits NT changes. ... the NT gain hung on
a gate that was an absolute tile count. Score across several geometries and write gates as ratios."

E7's kernels (Primus-Turbo MXFP4 training grouped GEMM) are not on this machine. The general relation -- a gate
on a count, tuned at one geometry, picks the wrong arm at another -- is measured on a delivered kernel that has
such a gate: the MXFP4 fused MoE small-token kernel (DeepSeek-V4-Flash family) chooses its TP stage-2 walk with
`UNROLL2 = M * (I // 128) <= 8`, tuned "at 4 tokens x 4 K chunks (inter 512)". Arms: the same kernel with the
walk forced unrolled / forced to a runtime loop, at the tuning geometry and at other model_dim / inter_dim /
n_experts. claim = the arm the gate picks there.
Line 210 (E8) is about ISA dumps of Primus-Turbo kernels: not measured here (see the report).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_workflow__08_8_rules_that_save_rounds", "page": "moe/grouped_workflow.md",
        "statements": [202]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_swiglu_limit_gate_up_"
            "interleaved_model_dim4096_n_experts256_topk6_inter_dim512/7f829107afe8cf06.json")
# (model_dim, n_experts, inter_dim): n_tokens
GEOMS = [((4096, 256, 512), [2, 4]),     # the tuning geometry: product 8 (unroll) and 16 (loop)
         ((4096, 256, 256), [4, 8]),     # inter 256: product 8, 16
         ((7168, 384, 512), [2, 4]),     # larger model_dim, more experts
         ((4096, 32, 2048), [1, 2]),     # wide inter: product 16, 32 even at one token
         ((7168, 384, 256), [1, 8])]     # product 2 and 16 at model_dim 7168


def task_of(D, E, I, tokens):
    axes = {"model_dim": D, "n_experts": E, "inter_dim": I, "gate_up_rows": 2 * I,
            "model_blocks": D // 32, "inter_blocks": I // 32}
    return kb.Task(kb.schema_text(TEMPLATE, axes=axes,
                                  workloads=[{"n_tokens": t} for t in tokens]))


def run(probe=False):
    unroll = kb.load_dir(HERE / "unroll")
    loop = kb.load_dir(HERE / "loop")
    points, notes = [], []
    for (D, E, I), tokens in GEOMS:
        task = task_of(D, E, I, tokens)
        for case in task.cases:
            M = int(case.split("n_tokens=")[1].split(",")[0])
            accs = {}
            for label, k in (("unroll", unroll), ("loop", loop)):
                acc = kb.accuracy(task, k.run, case)
                accs[label] = min(v.get("snr_db", -1) for v in acc.values())
            notes.append(f"D{D} E{E} I{I} M{M} snr_db {accs}")
            if probe:
                print(notes[-1], flush=True)
                continue
            if min(accs.values()) < 20:
                continue
            arms = {"unrolled TP stage-2 walk": unroll.run, "runtime-loop TP stage-2 walk": loop.run}
            if (D, E, I) == (4096, 256, 512) and M == 4:
                arms["runtime-loop TP stage-2 walk (control copy)"] = loop.run
            t = kb.time_kernels(task, case, arms)
            prod = M * (I // 128)
            place = {"op": "fused_moe", "model_dim": D, "n_experts": E, "topk": 6, "inter_dim": I, "n_tokens": M,
                     "gate_product": prod}
            points.append(kb.point(place, t["unrolled TP stage-2 walk"], t["runtime-loop TP stage-2 walk"],
                                   labels=("unrolled TP stage-2 walk", "runtime-loop TP stage-2 walk"),
                                   claim="a" if prod <= 8 else "b",
                                   original=(D, E, I) == (4096, 256, 512), line=202))
            if "runtime-loop TP stage-2 walk (control copy)" in t:
                points.append(kb.point(place, t["runtime-loop TP stage-2 walk"],
                                       t["runtime-loop TP stage-2 walk (control copy)"],
                                       labels=("runtime-loop TP stage-2 walk", "same, second label"),
                                       control=True, line=202))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    run(probe=True)
