"""flydsl/kernels/flydsl_kernel_library.md, section "FlyDSL MoE kernels described in the case pages" (no evidence ids).

Line 164: "16x16-shuffled weights, hidden 6144, top-9, 257 experts, inter dim 256, at 8-64 tokens | the routing sort
folded into stage 1 ...; MXFP4 quantization of the activations inside stage 1; a bf16x2 atomic stage 2 ported from
aiter's mxfp4_gemm2.py, with kernel arguments preloaded into SGPRs"
Line 144: "Several items below run only at token counts where their kernel is not the one to use (aiter or another
kernel is faster there); the rows give the token counts."

Places: n_tokens 8, 16, 32, 64 (the fold kernel's whole range; it raises at any other count).
Arms: the delivered fold kernel (5d5b47d0fbd5c2ba), the same kernel with stage 2's kernarg preload removed
(fold_nopreload/, one edit in g2_port.py), the delivered all-m kernel of the same layer (f13fecf15dbe0a9d), aiter's
baseline. Control: the fold kernel under two labels.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__06_flydsl_moe_kernels_described_in_the_case",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [144, 164]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/"
FOLD = IMPLS + "5d5b47d0fbd5c2ba.json"
ALLM = IMPLS + "f13fecf15dbe0a9d.json"
HERE = Path(__file__).resolve().parent


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(FOLD, workloads=[{"n_tokens": m} for m in (8, 16, 32, 64)]))
    fold = kb.load_impl(FOLD)
    allm = kb.load_impl(ALLM)
    nopre = kb.load_dir(HERE / "fold_nopreload")
    for case in task.cases:
        m = int(kb._case_axes(case)["n_tokens"])
        place = {"op": "fused_moe", "model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": 256, "n_tokens": m}
        for label, k in (("fold", fold.run), ("nopre", nopre.run), ("allm", allm.run)):
            acc = kb.accuracy(task, k, case)["out"]
            notes.append(f"{case} {label} snr={acc.get('snr_db')}")
            if not (acc.get("snr_db", 0) > 20):
                raise RuntimeError(f"{case} {label} wrong output: {acc}")
        t = kb.time_kernels(task, case, {"fold": fold.run, "fold_again": fold.run, "nopre": nopre.run,
                                         "allm": allm.run}, baseline=True)
        F = "257/256 fold kernel (sort folded in stage 1, inline MXFP4 act quant, bf16x2 atomic stage 2, kernarg preload)"
        points.append(kb.point(place, t["fold"], t["fold_again"], labels=(F, F + " again"), control=True, line=164))
        points.append(kb.point(place, t["fold"], t["nopre"], labels=(F, "same, stage-2 kernarg preload removed"),
                               claim="a", line=164))
        points.append(kb.point(place, t["fold"], t["allm"], labels=(F, "257/256 all-m kernel (f13fec)"),
                               claim="a", line=164))
        points.append(kb.point(place, t["fold"], t["baseline"], labels=(F, "aiter baseline"), claim="a", line=144))
        points.append(kb.point(place, t["allm"], t["baseline"], labels=("257/256 all-m kernel (f13fec)", "aiter baseline"),
                               line=144))
    return {"points": points, "finding": "; ".join(notes)}
