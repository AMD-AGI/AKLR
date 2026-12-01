"""patterns/memory_bound.md, section "Symptom", line 26 (evidence E1; E3 is check_2.py):

  "How near is near: on fp8 x MXFP4 fused MoE at 32-112 tokens, kernels reading the weights of the experts their
   routes touch at 6.0-6.45 TB/s, measured 1.04-1.28x over aiter (field, E1)."

The Kimi-K3 SiTUv2 fused MoE kernels are delivered here: TP (896 experts, inter 384; d4c3f76fbb578b0e at 32 and
64 tokens, 54abf86b347e3dfd at 112; the 40-112 definition 279f0e732d27c757 carries no sources here) and EP8 (112 of
896 experts local, inter 3072, a1882dbbadc2d374 at 40 and 112 tokens). Read: the delivered kernel against aiter's baseline on AKLR's graph timer (paired rounds), and
the touched experts' weight bytes (2,193,408 B per expert at inter 384, 17,547,264 B at inter 3072: fp4 w1, w2 and
E8M0 scales, counted from the task's own topk_ids and expert mask) over each arm's median time.
"""
import sys; sys.path.insert(0, "/exp")

import kbcheck as kb

META = {"order": "patterns__memory_bound__00_symptom", "page": "patterns/memory_bound.md", "statements": [26]}
ROOT = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
TP = ROOT + "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
EP8 = (ROOT + "fused_moe_situv2_has_expert_mask_act_quant8_gate_up_interleaved_model_dim3584_n_experts112_topk16_"
       "inter_dim3072_global_experts896/")
# (layout, delivered definition, bytes per expert, token counts read); 279f0e732d27c757 (TP, 40-112 tokens) carries
# no sources on this machine, so TP is read with its neighbours d4c3f76fbb578b0e (4-64) and 54abf86b347e3dfd (96-384)
KERNELS = [("TP", TP + "d4c3f76fbb578b0e.json", 2193408, {32, 64}),
           ("TP", TP + "54abf86b347e3dfd.json", 2193408, {112}),
           ("EP8", EP8 + "a1882dbbadc2d374.json", 17547264, {40, 112})]


def run():
    import torch
    points, notes = [], []
    for layout, path, expert_bytes, want in KERNELS:
        task = kb.Task.of_file(path)
        kernel = kb.load_impl(path)
        cases = [c for c in task.cases if int(kb._case_axes(c)["n_tokens"]) in want]
        for case in cases:
            tokens = int(kb._case_axes(case)["n_tokens"])
            acc = kb.accuracy(task, kernel.run, case)
            call = task.kernel_call(case)
            ids = torch.unique(call["topk_ids"].flatten()).cpu()
            mask = call.get("expert_mask")
            if mask is not None:
                local = mask.cpu().bool()
                ids = ids[local[ids.long()]] if len(local) > int(ids.max()) else ids
            touched = len(ids)
            nbytes = touched * expert_bytes
            t = kb.time_kernels(task, case, {"delivered": kernel.run}, baseline=True)
            place = {"op": "fused_moe", "layout": layout, "n_tokens": tokens, "experts_touched": touched}
            points.append(kb.point(place, t["delivered"], t["baseline"],
                                   labels=(f"delivered FlyDSL fused MoE {layout}", "aiter fused_moe"),
                                   claim="a", line=26, original=True))
            for name in ("delivered", "baseline"):
                tbs = [nbytes / (us * 1e-6) / 1e12 for us in t[name]]
                points.append(kb.value(place, tbs, what=f"touched-expert bytes / time TB/s, {name}", unit="TB/s",
                                       claimed=6.2 if name == "delivered" else None, tolerance_pct=5.0, line=26,
                                       original=True))
            notes.append(f"{layout} {tokens} tok: {touched} experts touched, {nbytes / 1e6:.0f} MB, "
                         f"accuracy {acc}")
        if path.endswith("d4c3f76fbb578b0e.json") and cases:
            t = kb.time_kernels(task, cases[0], {"delivered": kernel.run, "delivered (control copy)": kernel.run})
            place = {"op": "fused_moe", "layout": layout, "n_tokens": int(kb._case_axes(cases[0])["n_tokens"])}
            points.append(kb.point(place, t["delivered"], t["delivered (control copy)"],
                                   labels=("delivered", "delivered (control copy)"), control=True, line=26))
    return {"points": points, "finding": "; ".join(notes)[:3000]}
