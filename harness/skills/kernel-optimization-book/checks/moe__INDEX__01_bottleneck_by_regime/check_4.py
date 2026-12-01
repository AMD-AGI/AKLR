"""moe/INDEX.md, "Bottleneck by regime", line 59, its description of the kernels' code: "At m 1 every kernel measured
here runs two launches, no sort and a workgroup set per route ...; at m 2 the 33-expert kernel runs four launches".

Not a timing: the kernels one call of each delivered kernel launches, counted with torch.profiler (kernel events
of one call after warm-up), at m 1 and 2. The workgroup count of each launch is read from the trace where the
profiler gives it.
"""
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "moe__INDEX__01_bottleneck_by_regime", "page": "moe/INDEX.md", "statements": [59]}

D = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
KERNELS = {
    "257 experts, inter 256": (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/"
                               "f13fecf15dbe0a9d.json", {"n_experts": 257, "inter_dim": 256}, [1, 2], {1: 2}),
    "33 experts, inter 2048": (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts33_topk9_inter_dim2048/"
                               "fa7e6f02d24a4982.json", {"n_experts": 33, "inter_dim": 2048}, [1, 2], {1: 2, 2: 4}),
    "65 experts, inter 2048": (D + "fused_moe_shuffled_16x16_model_dim6144_n_experts65_topk9_inter_dim2048/"
                               "d0d05b32522e5cb2.json", {"n_experts": 65, "inter_dim": 2048}, [1, 2], {1: 2}),
    "clamped swiglu 256 experts, inter 512": (
        D + "fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts256_topk6_inter_dim512/"
        "7f829107afe8cf06.json", {"n_experts": 256, "inter_dim": 512, "model_dim": 4096}, [1, 2], {1: 2}),
    "clamped swiglu 256 experts, inter 256": (
        D + "fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts256_topk6_inter_dim256/"
        "8e1a32b04ba2889d.json", {"n_experts": 256, "inter_dim": 256, "model_dim": 4096}, [1, 2], {1: 2}),
}


def run():
    import torch
    from torch.profiler import ProfilerActivity, profile

    points, notes = [], []
    for name, (impl, axes, tokens, claimed) in KERNELS.items():
        task = kb.Task(kb.schema_text(impl, workloads=[{"n_tokens": t} for t in tokens]))
        kernel = kb.load_impl(impl)
        for case in task.cases:
            m = int(kb._case_axes(case)["n_tokens"])
            call = task.kernel_call(case)
            with kb.card():
                for _ in range(3):
                    kernel.run(**call)
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    kernel.run(**call)
                    torch.cuda.synchronize()
            events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
                      and "memcpy" not in e.name.lower() and "memset" not in e.name.lower()]
            names = [e.name[:60] for e in events]
            notes.append(f"{name} m={m}: {len(events)} kernels: {names}")
            points.append(kb.value({"op": "fused_moe", "model_dim": axes.get("model_dim", 6144), **axes,
                                    "n_tokens": m}, [float(len(events))], what="kernel launches per call",
                                   unit="launches", claimed=claimed.get(m), tolerance_pct=0.0,
                                   original=m in claimed, line=59, kernels=names))
    return {"points": points, "finding": " | ".join(notes)}
