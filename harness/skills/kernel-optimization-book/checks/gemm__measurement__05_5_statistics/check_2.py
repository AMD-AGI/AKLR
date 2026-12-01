"""gemm/measurement.md, section 5 "Statistics".

line 141: "Under graph replay the mode can be fixed per capture: recapture each arm several times. (field, E32) On a
           fused-MoE stage 1, one binary ran 224-226 or 267-271 us per captured graph, in three sessions."
           E32: fused_moe situv2 fp8 x MXFP4, 896 experts, top-16, n_tokens 2732, stage 1 t64x128x256.
line 139: "... a cell with two modes needs the minimum over many processes."

AKLR's graph timer captures a new CUDA graph for every reading, so a mode fixed per capture shows here as readings
that fall into two clusters within one process. The op's baseline is aiter's own FlyDSL 2-stage MoE for this config
(stage 1 flydsl_mxmoe_g1_a8w4_32x128x256_..._situv2, stage 2 flydsl_moe2_..._t32x256x128_atomic): it is read
against itself (two labels, same tensors) and against itself on a second allocation of the same inputs, at the
original n_tokens 2732 and at 893, 9397 and 16384, 16 rounds: 32 captures per place per run on one set of tensors.
(The delivered kernel of this schema, a4476f79, read -3 dB SNR against the baseline here, so it is not timed.) Per run and place: the ratio of the slowest to the fastest capture, and the share
of captures more than 5% above the run's fastest (the slow mode of E32 is +18% on stage 1, so +5% or more on the
whole op unless stage 1 is a small part of it).
"""
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__05_5_statistics", "page": "gemm/measurement.md", "statements": [139, 141]}

MOE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
       "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/")
PLACES = ((MOE + "a4476f79f5fc47c8.json", (893, 2732)), (MOE + "cd34c815d08c302d.json", (9397, 16384)))


def run():
    points = []
    for path, tokens in PLACES:
        task = kb.Task.of_file(path)  # the delivered schema itself: its workloads carry the situv2 beta scalars
        moe = task.contract.baseline.baseline
        for case in task.cases:
            n_tokens = int(kb._case_axes(case)["n_tokens"])
            original = n_tokens == 2732
            call, other = task.api_call(case), task.api_call(case)
            arms = {"moe": lambda: moe(**call), "moe again": lambda: moe(**call),
                    "moe, other tensors": lambda: moe(**other)}
            times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms, rounds=16).items()}
            place = {"op": "fused_moe", "activation": "situv2", "n_experts": 896, "topk": 16, "model_dim": 3584,
                     "inter_dim": 384, "n_tokens": n_tokens, "arm": "aiter baseline (FlyDSL 2-stage, a8w4)"}
            points.append(kb.point(place, times["moe"], times["moe again"], labels=("moe", "moe again"),
                                   control=True, original=original, line=141))
            points.append(kb.point(place, times["moe"], times["moe, other tensors"],
                                   labels=("moe", "moe, other tensors"), original=original, line=141))
            captures = list(times["moe"]) + list(times["moe again"])
            fastest = min(captures)
            points.append(kb.value(place, [max(captures) / fastest], unit="ratio", line=141, original=original,
                                   what="slowest over fastest of 32 captures on one set of tensors (one per run)"))
            points.append(kb.value(place, [sum(c > 1.05 * fastest for c in captures) / len(captures)],
                                   unit="share", line=141, original=original,
                                   what="share of captures >5% above the run's fastest (one per run)"))
            points.append(kb.value(place, [fastest], line=139, original=original,
                                   what="min of 32 captures (one per run)"))
            points.append(kb.value(place, [statistics.median(captures)], line=139, original=original,
                                   what="median of 32 captures (one per run)"))
    return {"points": points,
            "finding": "per-capture spread of aiter's FlyDSL situv2 MoE (896 experts, top-16) at 4 n_tokens"}
