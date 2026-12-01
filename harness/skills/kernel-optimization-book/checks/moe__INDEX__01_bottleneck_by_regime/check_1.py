"""moe/INDEX.md, "Bottleneck by regime", lines 59 and 64.

Line 59 (E1, E7): "m 1-2 (6-18 routes): With 257 experts at inter 256 there is little work per call and the fixed
costs weigh: streaming the 23-45 MB of touched weights is 33-46% of the call; with 33 or 65 experts at inter 2048,
streaming the 180-321 MB of touched weights is 67-75% of it (E7). At m 1 every kernel measured here runs two
launches, no sort and a workgroup set per route, and all four kernel families read 1.26-3.36x over aiter (E1)".
Line 64 (E4): "m 64-4096 with 33 local experts ... read 1.030-1.609 over aiter at every m from 64".

Arms: the delivered FlyDSL kernel of each shape against AKLR's baseline (aiter), and a Triton read-only stream of a
buffer the size of the touched experts' weight bytes (w1, w2 and their scales of every expert the case's topk_ids
name), timed in the same rounds. The share of E7 is read here per round as stream time / delivered call time on
AKLR's ruler (kernel time in a CUDA graph, cache flushed): E7 used graph wall clock less one empty launch, so the
share here leaves out the launch gaps of the call (it is an upper bound of E7's share for a call of two launches).
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hbm_read import reader  # noqa: E402

META = {"order": "moe__INDEX__01_bottleneck_by_regime", "page": "moe/INDEX.md", "statements": [59, 64]}

D = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
SHAPES = {
    # name: (impl, place axes, token counts, claimed speedup over aiter at m 1 (E1), claimed share at m 1 / 2 (E7))
    "e257_i256": (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/f13fecf15dbe0a9d.json",
                  {"model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": 256}, [1, 2, 8], 2.472,
                  {1: 0.331, 2: 0.463}),
    "e33_i2048": (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts33_topk9_inter_dim2048/fa7e6f02d24a4982.json",
                  {"model_dim": 6144, "n_experts": 33, "topk": 9, "inter_dim": 2048}, [1, 2, 64, 512, 4096], 1.258,
                  {1: 0.71, 2: 0.71}),
    "e65_i2048": (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts65_topk9_inter_dim2048/d0d05b32522e5cb2.json",
                  {"model_dim": 6144, "n_experts": 65, "topk": 9, "inter_dim": 2048}, [1, 2], 1.353,
                  {1: 0.71, 2: 0.71}),
    "swiglu_e256_i512": (D + "fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts256_"
                         "topk6_inter_dim512/7f829107afe8cf06.json",
                         {"model_dim": 4096, "n_experts": 256, "topk": 6, "inter_dim": 512, "act": "clamped swiglu"},
                         [1], 3.089, {}),
    "swiglu_e256_i256": (D + "fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts256_"
                         "topk6_inter_dim256/8e1a32b04ba2889d.json",
                         {"model_dim": 4096, "n_experts": 256, "topk": 6, "inter_dim": 256, "act": "clamped swiglu"},
                         [1], 3.015, {}),
}
# E4, line 64: speedup over aiter of the 33-expert kernel at m 64, 128, 256, 512, 1024, 2048, 4096
E4 = {64: 1.030, 128: 1.147, 256: 1.109, 512: 1.257, 1024: 1.609, 2048: 1.081, 4096: 1.070}


def _touched_bytes(call):
    import torch

    n_experts = int(call["w1"].shape[0])
    per_expert = sum(call[name].numel() * call[name].element_size() for name in ("w1", "w2", "w1_scale", "w2_scale")
                     ) / n_experts
    touched = int(torch.unique(call["topk_ids"]).numel())
    return touched, int(per_expert * touched)


def run():
    import torch

    points, notes = [], []
    control_done = False
    for name, (impl, axes, tokens, e1, e7) in SHAPES.items():
        task = kb.Task(kb.schema_text(impl, workloads=[{"n_tokens": t} for t in tokens]))
        kernel = kb.load_impl(impl)
        for case in task.cases:
            m = int(kb._case_axes(case)["n_tokens"])
            place = {"op": "fused_moe", **axes, "n_tokens": m}
            acc = kb.accuracy(task, kernel.run, case)["out"]
            notes.append(f"{name} m={m}: snr {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] > 10.0, (name, case, acc)  # the contract's MXFP4 bound
            call = task.kernel_call(case)
            touched, nbytes = _touched_bytes(call)
            buf = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            stream = reader(buf)
            arms = {"delivered FlyDSL": kernel.run, "read-only stream of touched weights": lambda **kw: stream()}
            if not control_done:
                arms["delivered FlyDSL (again)"] = kernel.run
            t = kb.time_kernels(task, case, arms, baseline=True)
            claim_e1 = "a" if m == 1 else None
            line = 64 if (name == "e33_i2048" and m >= 64) else 59
            claim = "a" if line == 64 else claim_e1
            points.append(kb.point(place, t["delivered FlyDSL"], t["baseline"],
                                   labels=("delivered FlyDSL kernel", "aiter (AKLR baseline)"), claim=claim,
                                   original=(m == 1 or line == 64), line=line,
                                   claimed_speedup=e1 if m == 1 else E4.get(m)))
            points.append(kb.value(place, [b / a for a, b in zip(t["delivered FlyDSL"], t["baseline"])],
                                   what="speedup of the delivered kernel over aiter", unit="x",
                                   claimed=e1 if m == 1 else E4.get(m), original=(m == 1 or line == 64),
                                   line=line))
            if line == 59:
                share = [s / a for s, a in zip(t["read-only stream of touched weights"], t["delivered FlyDSL"])]
                points.append(kb.value(place, share, what=f"stream of the touched weights ({touched} experts, "
                                       f"{nbytes / 1e6:.1f} MB) over the delivered call time", unit="fraction",
                                       claimed=e7.get(m), original=m in e7, line=59, touched_experts=touched,
                                       touched_mb=nbytes / 1e6))
                points.append(kb.value(place, [nbytes / s / 1e6 for s in t["read-only stream of touched weights"]],
                                       what="read-only stream rate of the touched bytes", unit="TB/s", line=59))
            if not control_done:
                points.append(kb.point(place, t["delivered FlyDSL"], t["delivered FlyDSL (again)"],
                                       labels=("delivered FlyDSL", "delivered FlyDSL (again)"), control=True,
                                       line=59))
                control_done = True
            del buf
    return {"points": points, "finding": "; ".join(notes)}
