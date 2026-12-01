"""moe/few_tokens.md, Counter-signals, line 147 (no evidence): "4 tokens, and 128 or more. Not built folded, so not
measured. ... At 128 or more the replicated sort grows with 9M items, and it runs in every workgroup of a grid that
grows with M (estimated)."

Arms: fold257_more/ is the page's kernel (delivered 5d5b47d0fbd5c2ba: 257 experts, top-9, model dim 6144, inter 256,
the sort rebuilt in every stage-1 workgroup, atomic stage 2) with 4, 128 and 256 added to its token list (one line);
against aiter's baseline (sort node + two stages). The fold is compared with aiter, not with an unfolded build of
the same kernel: none exists for this shape.
"""
import os, sys
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
META = {"order": "moe__few_tokens__05_counter_signals", "page": "moe/few_tokens.md", "statements": [147]}
T = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json"
FOLD = "fold: sort rebuilt in every stage-1 workgroup, atomic stage 2"


def run():
    k = kb.load_dir(os.path.join(HERE, "fold257_more"))
    task = kb.Task(kb.schema_text(T, workloads=[{"n_tokens": n} for n in (4, 8, 32, 64, 128, 256)]))
    points, notes = [], []
    for case in task.cases:
        t = int(case.split("=")[1])
        snr = kb.accuracy(task, k.run, case)["out"]["snr_db"]
        notes.append(f"{case} fold SNR {snr:.1f} dB")
        if snr < 40:
            raise RuntimeError(f"{case}: fold SNR {snr:.1f} dB")
        times = kb.time_kernels(task, case, {FOLD: k.run}, baseline=True)
        place = {"op": "fused_moe", "n_experts": 257, "topk": 9, "model_dim": 6144, "inter_dim": 256, "n_tokens": t}
        points.append(kb.point(place, times[FOLD], times["baseline"], labels=(FOLD, "aiter: sort node + 2 stages"),
                               claim=None, original=False, line=147))
        if t == 8:
            c = kb.time_kernels(task, case, {"fold": k.run, "fold again": k.run})
            points.append(kb.point(place, c["fold"], c["fold again"], labels=("fold", "fold again"), control=True,
                                   line=147))
    return {"points": points, "finding": "; ".join(notes)}
