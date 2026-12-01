"""moe/grouped_lowprec.md line 32 (Route here when), no evidence cited:
"- You add fp8 or MX formats to a grouped kernel, or a quantized grouped kernel is slower than its bf16 or
  tensorwise sibling."

The premise measured: a grouped (MoE) kernel with activations quantized per call against its bf16-activation sibling
on the same MXFP4 weights. aiter's fused_moe (the op's baseline) on separated-SiLU MXFP4 MoE: aiter's default
activation dtype there (MXFP4, a4w4, quantized every call) against quant_dtype_a=bf16 (a16w4). Axes: tokens and
routes per expert (E256 top1: under 1 route per expert at 16 tokens, 16 at 4096; E33 top9 inter 2048: 4 to 1100).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__00_route_here_when", "page": "moe/grouped_lowprec.md", "statements": [32]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
SHAPES = [
    ("separated silu E256 top1 inter512 dim4096", IMPLS + "fused_moe_shuffled_16x16_model_dim4096_n_experts256_topk1_inter_dim512", [16, 256, 4096]),
    ("separated silu E33 top9 inter2048 dim6144", IMPLS + "fused_moe_shuffled_16x16_model_dim6144_n_experts33_topk9_inter_dim2048", [16, 256, 4096]),
]
A = "a4w4 mxfp4 activations quantized per call"
B = "a16w4 bf16 activations"


def _arm(call, q_dtype):
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    act = {m.name.lower(): m for m in ActivationType.__members__.values()}[call.get("activation", "silu")]
    qt = {m.name.lower(): m for m in QuantType.__members__.values()}[call["quant_type"]]
    kw = dict(expert_mask=call.get("expert_mask"), activation=act, quant_type=qt,
              doweight_stage1=call.get("doweight_stage1", False), w1_scale=call.get("w1_scale"),
              w2_scale=call.get("w2_scale"), dtype=call.get("out_dtype"), quant_dtype_a=q_dtype)
    return lambda: fused_moe(call["hidden_states"], call["w1"], call["w2"], call["topk_weights"],
                             call["topk_ids"], **kw)


def _snr(a, b):
    import math
    a, b = a.double().flatten(), b.double().flatten()
    n = float(((a - b) ** 2).sum())
    return math.inf if n == 0 else 10 * math.log10(float((b * b).sum()) / n)


def run():
    import glob
    import torch
    from aiter import dtypes
    points, notes = [], []
    control_done = False
    for name, folder, tokens in SHAPES:
        template = sorted(glob.glob(folder + "/*.json"))[0]
        task = kb.Task(kb.schema_text(template, workloads=[{"n_tokens": t} for t in tokens]))
        for case in task.cases:
            call = task.api_call(case)
            quant, bf16 = _arm(call, None), _arm(call, dtypes.bf16)
            try:
                with kb.card():
                    ref = task.contract.baseline.baseline(**task.api_call(case))["out"]
                    oq = quant().clone()
                    ob = bf16().clone()
                    torch.cuda.synchronize()
            except RuntimeError as error:
                notes.append(f"{name} {case}: an arm does not run on aiter: {error}")
                continue
            notes.append(f"{name} {case}: SNR vs baseline: a4w4 {_snr(oq, ref):.1f} dB, a16w4 {_snr(ob, ref):.1f} dB")
            arms = {A: quant, B: bf16}
            if not control_done:
                arms[B + " (again)"] = _arm(call, dtypes.bf16)
            times = kb.time_arms(task, arms)
            times = {k: kb._at_case(v, case) for k, v in times.items()}
            place = {"op": "fused_moe", "shape": name,
                     **{k: int(v) for k, v in kb._case_axes(case).items()}}
            points.append(kb.point(place, times[A], times[B], labels=(A, B), claim=None, original=False, line=32))
            if not control_done:
                points.append(kb.point(place, times[B + " (again)"], times[B], labels=(B + " (again)", B),
                                       control=True, line=32))
                control_done = True
    return {"points": points, "notes": notes,
            "finding": "same MXFP4 weights, activation dtype only (mxfp4 per call vs bf16): who wins per shape and tokens"}
