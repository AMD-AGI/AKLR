"""moe/grouped_lowprec.md §3, line 101 (E11): the share of the delivered MXFP4 fused MoE's time that is its stage-2
(down) GEMM, so that check_2's whole-op gaps (scales loaded at use vs prefetched; the k0-scales probe) can be read as
a fraction of the GEMM they changed. Stage-2 time = op time - op time with the stage-2 call skipped, per paired round.
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__03_3_pack_four_e8m0_per_dword_per_group_whe",
        "page": "moe/grouped_lowprec.md", "statements": [101]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_has_num_local_"
            "tokens_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts32_topk6_inter_dim2048_global_experts256/"
            "bf632f3d14712f5c.json")
HERE = os.path.dirname(os.path.abspath(__file__))
TOKENS = [int(t) for t in os.environ.get("KB_TOKENS", "16,256,2048,8192,32768").split(",")]
FULL, NOS2 = "aiter 2-stage, full op", "same, stage-2 call skipped"


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    ref = kb.load_dir(os.path.join(HERE, "ref"))
    nos2 = kb.load_dir(os.path.join(HERE, "nos2"))
    points = []
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        times = kb.time_kernels(task, case, {FULL: ref.run, FULL + ", control": ref.run, NOS2: nos2.run})
        place = {"op": "fused_moe", "n_tokens": t, "model_dim": 4096, "inter_dim": 2048, "n_experts": 32,
                 "topk": 6, "global_experts": 256, "quant": "a8w4 mxfp4", "routes_per_local_expert": t * 6 / 256}
        points.append(kb.point(place, times[FULL], times[FULL + ", control"], labels=(FULL, FULL + ", control"),
                               control=True, line=101))
        s2 = [f - n for f, n in zip(times[FULL], times[NOS2])]
        points.append(kb.value(place, s2, what="stage-2 (down GEMM) time, us", line=101))
        points.append(kb.value(place, [100.0 * x / f for x, f in zip(s2, times[FULL])],
                               what="stage-2 share of the op, %", unit="%", line=101))
    return {"points": points, "finding": "stage-2 time and share per n_tokens"}
