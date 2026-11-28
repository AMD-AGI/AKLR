"""moe/grouped_lowprec.md §9, line 202 (unmarked, no evidence id; points to grouped_tile_pricing.md §2):
"Raising fp4 occupancy by splitting the 256×256 tile over eight waves halves each wave's MFMA stream
(`grouped_tile_pricing.md` §2). Raise the per-wave feed at one wave per SIMD instead."

The kernel the statement is about (Turbo's MXFP4 grouped training GEMM, 256x256 tiles) is not on this machine. The
general relation (the same MXFP4 tile split over 8 waves instead of 4, so each wave issues half the MFMAs per K step,
is slower) is measured on the delivered MXFP4 MoE here: the Gluon MiniMax-M2 kernel (64 experts, model dim 3072,
inter dim 1536, top-8), whose two MXFP4 expert GEMMs run 64 x BN tiles (BN 128 at n_tokens <= 2048, 256 above) on 4
waves. w4/ is that kernel unchanged; w8/ splits each tile over 8 waves (warps_per_cta [2, 4]); make_variants.py
writes both from the delivered JSON. The time read is the whole MoE call (router, sort, both GEMMs, combine), so the
GEMMs' share of the gap is diluted by the parts left unchanged.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__09_9_why_mxfp4_grouped_does_not_reach_2_mxf", "page": "moe/grouped_lowprec.md",
        "statements": [202]}
HERE = Path(__file__).resolve().parent
T = "/exp/aklr/aklr/plugins/sglang/models/minimax_m2/impls/triton/minimax_m2_mxfp4_moe_shuffled_16x16_model_dim3072_n_routed256_n_experts64_inter_dim1536/d91394202d606f1c.json"
TOKENS = (256, 1024, 2048, 4096, 8192, 16384)
CONTROL = 8192
A = "MXFP4 expert GEMM 64xBN tile on 4 waves (delivered)"
B = "same tile split over 8 waves (2x4)"


def run():
    if not (HERE / "w8" / "kernel.py").exists():
        import subprocess
        subprocess.run([sys.executable, str(HERE / "make_variants.py")], check=True)
    task = kb.Task(kb.schema_text(T, workloads=[{"n_tokens": t} for t in TOKENS]))
    w4, w8 = kb.load_dir(str(HERE / "w4")), kb.load_dir(str(HERE / "w8"))
    points, acc = [], {}
    for case in task.cases:
        n = int(case.split("=")[1])
        r4, r8 = kb.accuracy(task, w4.run, case), kb.accuracy(task, w8.run, case)
        acc[case] = (round(r4["out"]["snr_db"], 2), round(r8["out"]["snr_db"], 2))
        # held to the delivered kernel's own SNR at the case, less 0.5 dB
        assert r8["out"]["snr_db"] >= r4["out"]["snr_db"] - 0.5 and r8["out"]["nonfinite_match"], (case, r4, r8)
        arms = {"w4": w4.run, "w8": w8.run}
        if n == CONTROL:
            arms["w4_again"] = w4.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "minimax_m2_mxfp4_moe", "n_tokens": n, "n_experts": 64, "model_dim": 3072, "inter_dim": 1536,
                 "topk": 8, "block_n": 128 if n <= 2048 else 256, "block_m": 64}
        points.append(kb.point(place, t["w4"], t["w8"], labels=(A, B), claim="a", original=False, line=202))
        if n == CONTROL:
            points.append(kb.point(place, t["w4"], t["w4_again"], labels=(A, A + " (again)"), control=True, line=202))
    return {"points": points, "accuracy_snr_db_w4_w8": acc,
            "finding": "4 waves vs the same MXFP4 tile on 8 waves, whole MoE call, per n_tokens: see points"}
