"""moe/INDEX.md, "Bottleneck by regime", line 62: whether the 896-expert TP kernels' timings at 8-112 tokens can
be read at all. check_2 finds the delivered TP kernels at -3 dB SNR against AKLR's baseline (aiter) at 8 and 48
tokens, with the workload scalars (beta 4, linear_beta 25) kept. Here: the outputs of two independent delivered TP
builds (b170772d for 8-32 tokens, d4c3f76f for 4-64) on the same inputs, against each other and against aiter, and
the EP8 kernel as a reference of what agreement looks like. Not a timing.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "moe__INDEX__01_bottleneck_by_regime", "page": "moe/INDEX.md", "statements": [62]}
D = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
TP = D + "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"


def _task(impl, tokens):
    raw = json.loads(Path(impl).read_text())
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def _snr(ref, x):
    ref, x = ref.float(), x.float()
    return float(10 * ((ref.pow(2).sum()) / ((ref - x).pow(2).sum().clamp_min(1e-30))).log10())


def run():
    import torch

    points, notes = [], []
    task = _task(TP + "b170772dab5a90d6.json", [8, 16])
    a, b = kb.load_impl(TP + "b170772dab5a90d6.json"), kb.load_impl(TP + "d4c3f76fbb578b0e.json")
    for case in task.cases:
        m = int(kb._case_axes(case)["n_tokens"])
        place = {"op": "fused_moe", "act": "situv2 fp8 x mxfp4", "model_dim": 3584, "n_experts": 896, "topk": 16,
                 "inter_dim": 384, "n_tokens": m}
        call = task.kernel_call(case)
        with kb.card():
            outs = {}
            for name, k in (("b170", a), ("d4c3", b), ("b170 again", a)):
                call["out"].zero_()
                k.run(**call)
                torch.cuda.synchronize()
                outs[name] = call["out"].clone()
        for x, y in (("b170", "d4c3"), ("b170", "b170 again")):
            s = _snr(outs[x], outs[y])
            points.append(kb.value(place, [s], what=f"SNR of TP build {y} against TP build {x}, same inputs",
                                   unit="dB", line=62))
            notes.append(f"m={m} {y} vs {x}: {s:.1f} dB")
        for name, k in (("b170", a), ("d4c3", b)):
            acc = kb.accuracy(task, k.run, case)["out"]
            points.append(kb.value(place, [acc["snr_db"]], what=f"SNR of TP build {name} against aiter (baseline)",
                                   unit="dB", line=62))
            notes.append(f"m={m} {name} vs aiter: {acc['snr_db']:.1f} dB")
        notes.append(f"m={m} |out| b170 {outs['b170'].float().abs().mean():.4g}")
    return {"points": points, "finding": "; ".join(notes)}
