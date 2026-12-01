"""moe/grouped_workflow.md §4 "Step 2 — audit group mapping and tile order before the body", line 126 (unmarked):

  "Do the layouts share a configuration they should not? NT and wgrad want opposite orders; give each its own
   default and its own race."

The relation tested: one tile-order knob (8 contiguous XCD slices against the hardware's bid % 8 round-robin)
picks one winner on the NT (M-split) layout and the other on the variable-K wgrad layout.
  NT: the delivered FlyDSL MXFP4 fused MoE (model_dim 4096, 32 local of 257 experts, top-2, inter 4096; its large-M
      path has the knob). variants/x8g4 = delivered (8 contiguous XCD slices, GROUP_M 4); variants/x1g4 = the
      same source with identity XCD order (copied from the check of grouped_scheduling.md §2).
  wgrad: no variable-K kernel is delivered here (wgrad is training); the minimal bf16 Triton variable-K wgrad
      vk_wgrad.py (beside this file, from the check of grouped_scheduling.md §1); arms differ only in the
      tile -> bid permutation.
Axes: NT tokens (row tiles per expert ~1 / ~4) with B[g] 16 MB > 4 MB L2; wgrad skew heavy / balanced.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_workflow__04_4_step_2_audit_group_mapping_and_tile_or",
        "page": "moe/grouped_workflow.md", "statements": [126]}
HERE = Path(__file__).resolve().parent
MOE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
       "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SL, RR = "8 contiguous XCD slices", "bid%8 round-robin (identity XCD order)"


def hist(kind, G, total):
    if kind == "balanced":
        share = [1.0 / G] * G
    else:
        top = [0.62, 0.12, 0.07, 0.05]
        share = [(1.0 - sum(top)) / (G - 4)] * G
        share[:4] = top
    return [int(round(s * total / 64)) * 64 for s in share]


def run():
    import torch
    import vk_wgrad as vk
    points, notes = [], []
    # NT: delivered fused MoE, slices vs identity, both GROUP_M 4
    arms = {"x8g4": kb.load_dir(HERE / "variants" / "x8g4"), "x1g4": kb.load_dir(HERE / "variants" / "x1g4")}
    task = kb.Task(kb.schema_text(MOE, workloads=[{"n_tokens": 16384}, {"n_tokens": 65536}]))
    for case in task.cases:
        n_tokens = int(case.split("n_tokens=")[1].split(",")[0])
        snr = {n: kb.accuracy(task, k.run, case)["out"]["snr_db"] for n, k in arms.items()}
        assert abs(snr["x8g4"] - snr["x1g4"]) < 0.5, (case, snr)
        notes.append(f"NT {case}: snr {snr}")
        runs = {n: k.run for n, k in arms.items()}
        ctrl = n_tokens == 65536
        if ctrl:
            runs["x8g4 again"] = arms["x8g4"].run
        t = kb.time_kernels(task, case, runs)
        place = {"op": "fused_moe", "layout": "NT (M-split)", "n_tokens": n_tokens, "model_dim": 4096,
                 "inter_dim": 4096, "n_experts": 32, "topk": 2, "dtype": "mxfp4", "B_gate_up_MiB": 16,
                 "group_m": 4}
        points.append(kb.point(place, t["x8g4"], t["x1g4"], labels=(SL + ", GROUP_M 4", RR + ", GROUP_M 4"),
                               claim="a", original=False, line=126))
        if ctrl:
            points.append(kb.point(place, t["x8g4"], t["x8g4 again"], labels=(SL + ", GROUP_M 4", SL + ", GROUP_M 4 again"),
                                   control=True, line=126))
    # wgrad: variable-K Triton kernel, slices vs round-robin
    clock = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    G, Mo, No, total = 32, 2944, 1536, 32768
    for skew in ("heavy", "balanced"):
        tok = hist(skew, G, total)
        x, dy, offs, w = vk.make(tok, Mo, No)
        ref = vk.reference(x, dy, offs)
        for r in (1, 0):
            w.zero_()
            vk.launch(x, dy, offs, w, r)
            torch.cuda.synchronize()
            err = ((w.float() - ref).abs().max() / ref.abs().max()).item()
            assert err < 1e-2, (skew, r, err)
            notes.append(f"wgrad {skew} run={r}: max rel err {err:.1e}")
        t = kb.time_arms(clock, {SL: lambda: vk.launch(x, dy, offs, w, 0), RR: lambda: vk.launch(x, dy, offs, w, 1)})
        place = {"op": "grouped_gemm_wgrad_variable_k", "layout": "wgrad (variable K)", "groups": G, "m_out": Mo,
                 "n_out": No, "tokens": total, "skew": skew, "hot_share": round(max(tok) / sum(tok), 3),
                 "dtype": "bf16", "tile": "128x128"}
        points.append(kb.point(place, t[SL], t[RR], labels=(SL, RR), claim="b", original=False, line=126))
        del x, dy, offs, w, ref
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "one XCD-order knob on an NT MoE GEMM and on a variable-K wgrad; see the verdict lines"}
