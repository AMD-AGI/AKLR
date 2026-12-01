"""moe/grouped_group_mapping.md §6, line 208: "Choose a boundary-body variant with a scalar branch on
`readfirstlane(block == last)`, so the whole wave takes one body (grouped_tile_pricing.md §4)."  (no evidence cited)

Measured on the FlyDSL fused MoE here (p4A of /shared/ab_kernels, 513 experts, top-k 11, dims 4096/512): its down
GEMM picks the body per workgroup with `if m_block * BM < rows:` (run the tile or skip it), rows pinned with
readfirstlane. Arms:
  pinned        as delivered: rows = readfirstlane(load), the branch is s_cbranch on an SGPR compare
  branch_vgpr   rows passed through `v_mov_b32` inline asm: the same value in every lane, but the compare is a
                VGPR compare and the branch becomes an exec-masked region (s_and_saveexec, skipped when exec = 0)
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__06_6_pin_every_lookup_result_with_readfirst",
        "page": "moe/grouped_group_mapping.md", "statements": [208]}

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim512/657d1f53cca5f5d9.json"
TOKENS = (88, 176, 256, 320)   # the only n_tokens this kernel runs are 88..320
ARMS = {"pinned": "scalar branch on readfirstlane(rows)",
        "branch_vgpr": "exec-masked branch on VGPR rows"}
SNR_BOUND = 40.0   # the delivered arm reads 45.2-45.7 dB against the baseline at these cases


def run():
    task = kb.Task(kb.schema_text(MOE, workloads=[{"n_tokens": t} for t in TOKENS]))
    kernels = {a: kb.load_dir(os.path.join(HERE, a)) for a in ARMS}
    points, bad = [], []
    for case in task.cases:
        t = int(case.split("=")[1])
        place = {"op": "fused_moe", "n_experts": 513, "topk": 11, "model_dim": 4096, "inter_dim": 512,
                 "n_tokens": t, "routes_per_expert": round(t * 11 / 513, 2)}
        for a, k in kernels.items():
            acc = kb.accuracy(task, k.run, case)["out"]
            if acc["snr_db"] < SNR_BOUND or not acc["nonfinite_match"]:
                bad.append((case, a, acc))
            points.append(kb.value(dict(place, arm=a), [acc["snr_db"]], what=f"snr_db of {ARMS[a]} vs baseline",
                                   unit="dB", line=208))
        runs = {a: k.run for a, k in kernels.items()}
        runs["pinned_again"] = kernels["pinned"].run
        times = kb.time_kernels(task, case, runs)
        points.append(kb.point(place, times["pinned"], times["branch_vgpr"],
                               labels=(ARMS["pinned"], ARMS["branch_vgpr"]), claim="a", original=False, line=208))
        if t == 88:
            points.append(kb.point(place, times["pinned"], times["pinned_again"],
                                   labels=(ARMS["pinned"], ARMS["pinned"] + " (again)"), control=True, line=208))
    finding = ("both arms correct (SNR >= %.0f dB); " % SNR_BOUND if not bad else f"WRONG OUTPUT: {bad}; ") + \
        "timing per place in points"
    return {"points": points, "finding": finding}
