"""moe/grouped_group_mapping.md §6 "Pin every lookup result with readfirstlane".

line 204: "Unpinned, a descriptor lands in VGPRs and every buffer access goes behind a waterfall loop
(../gemm/datapath.md §8). ... Pin the record count as well as the base: (field, E13) pinning only the base gave
different wrong rows on each run of one shape."  E13: Turbo bf16 grouped GEMM (Primus-Turbo#486), not on this machine.
line 200: "A value that feeds a buffer descriptor (base, record count) ... must be provably wave-uniform."

The general relation is measured on a FlyDSL fused MoE that is here (p4A of /shared/ab_kernels, 513 experts,
top-k 11, model dim 4096, inter dim 512), down GEMM (gemm2) weight descriptor `bq_rsrc`, four arms that differ only
in how that descriptor is built:
  pinned          as delivered: base = kernel argument (SGPR), record count = constant
  ext_vgpr        base SGPR, record count passed through `v_mov_b32` inline asm: same value in every lane, VGPR
  base_ext_vgpr   base and record count both through VGPR inline asm
  ext_lane        base SGPR, record count = bound + 16*lane (truly per-lane, never below the real extent)
The ISA of gemm2 (FLYDSL_DEBUG_DUMP_ASM) has 0 s_cbranch_execnz for `pinned` and 16 waterfall loops
(s_cbranch_execnz, 2 v_cmp_eq_u64 each) for the VGPR arms; outputs stay correct.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__06_6_pin_every_lookup_result_with_readfirst",
        "page": "moe/grouped_group_mapping.md", "statements": [200, 204]}

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim512/657d1f53cca5f5d9.json"
TOKENS = (88, 176, 256, 320)   # the only n_tokens this kernel runs are 88..320
ARMS = {"pinned": "SGPR descriptor (base and record count pinned)",
        "ext_vgpr": "record count in VGPR, base pinned (waterfall)",
        "base_ext_vgpr": "base and record count in VGPR (waterfall)",
        "ext_lane": "per-lane record count, base pinned (waterfall)"}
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
            for rep in range(3):    # E13 saw different wrong rows on each run: read the output three times
                acc = kb.accuracy(task, k.run, case)["out"]
                if acc["snr_db"] < SNR_BOUND or not acc["nonfinite_match"]:
                    bad.append((case, a, rep, acc))
            points.append(kb.value(dict(place, arm=a), [acc["snr_db"]], what=f"snr_db of {ARMS[a]} vs baseline",
                                   unit="dB", line=204))
        runs = {a: k.run for a, k in kernels.items()}
        runs["pinned_again"] = kernels["pinned"].run
        times = kb.time_kernels(task, case, runs)
        for a in ("ext_vgpr", "base_ext_vgpr", "ext_lane"):
            points.append(kb.point(dict(place, variant=a), times["pinned"], times[a],
                                   labels=(ARMS["pinned"], ARMS[a]), claim="a", original=False, line=204))
        if t == 88:
            points.append(kb.point(place, times["pinned"], times["pinned_again"],
                                   labels=(ARMS["pinned"], ARMS["pinned"] + " (again)"), control=True, line=204))
    finding = ("every unpinned arm gave correct output (min SNR >= %.0f dB) in 3 reads per case; " % SNR_BOUND
               if not bad else f"WRONG OUTPUT: {bad}; ") + "timing per place in points"
    return {"points": points, "finding": finding}
