"""moe/grouped_lowprec.md line 32 (Route here when), no evidence cited:
"- You add fp8 or MX formats to a grouped kernel, or a quantized grouped kernel is slower than its bf16 or
  tensorwise sibling."

The line is a routing pointer; what it presumes is that a grouped (MoE) kernel with quantized activations can be
slower than its bf16-activation sibling. This check measures that premise on aiter's fused_moe (the baseline) with
MXFP4 weights, the same weights and tokens for both arms, only the activation dtype changed (quant_dtype_a):
fp8 activations quantized every call (a8w4) against bf16 activations (a16w4). Two shapes from delivered schemas:
SiTUv2 E=896 top16 inter 384 (aiter's default there is a16w4) and interleaved clamped SwiGLU E=32 top6 inter 2048
(aiter's default there is bf16 below 256 tokens, fp8 from 256). Axis: tokens (routes per expert across 1..>100).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__00_route_here_when", "page": "moe/grouped_lowprec.md", "statements": [32]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
SHAPES = [
    ("situv2 E896 top16 inter384",
     IMPLS + "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/54abf86b347e3dfd.json",
     [16, 128, 1024, 8192]),
    ("interleave swiglu E32 top6 inter2048",
     IMPLS + "fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts32_topk6_inter_dim2048_global_experts256/bb6ccce6542567b1.json",
     [256, 2048]),
]


def _arm(task, call, fp8):
    """The baseline's own call (aiter fused_moe as AKLR runs it) with the activation dtype moved by the switches
    aiter reads per call: AITER_SITUV2_A8W4 for SiTUv2, AITER_BF16_FP8_MOE_BOUND for the interleaved SwiGLU."""
    import os
    baseline = task.contract.baseline.baseline
    situv2 = call.get("activation") == "situv2"
    if situv2:
        env = {"AITER_SITUV2_A8W4": "1" if fp8 else "0"}
    else:
        env = {"AITER_BF16_FP8_MOE_BOUND": "0" if fp8 else str(1 << 30)}
    from aiter.fused_moe import fused_moe as aiter_fused_moe
    from aiter import ActivationType, QuantType
    act = {m.name.lower(): m for m in ActivationType.__members__.values()}[call.get("activation", "silu")]
    qt = {m.name.lower(): m for m in QuantType.__members__.values()}[call["quant_type"]]
    kw = dict(expert_mask=call.get("expert_mask"), activation=act, quant_type=qt,
              doweight_stage1=call.get("doweight_stage1", False), w1_scale=call.get("w1_scale"),
              w2_scale=call.get("w2_scale"), num_local_tokens=call.get("num_local_tokens"),
              dtype=call.get("out_dtype"), swiglu_limit=call.get("swiglu_limit"), beta=call.get("beta"),
              linear_beta=call.get("linear_beta"), gate_mode=call.get("gate_mode", "separated"))

    def go():
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return aiter_fused_moe(call["hidden_states"], call["w1"], call["w2"], call["topk_weights"],
                                   call["topk_ids"], **kw)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return go


def _snr(a, b):
    import math
    a, b = a.double().flatten(), b.double().flatten()
    n = float(((a - b) ** 2).sum())
    return math.inf if n == 0 else 10 * math.log10(float((b * b).sum()) / n)


def run():
    import torch
    from aiter import dtypes
    points, notes = [], []
    control_done = False
    for name, template, tokens in SHAPES:
        task = kb.Task(kb.schema_text(template, workloads=[{"n_tokens": t} for t in tokens]))
        for case in task.cases:
            call = task.api_call(case)
            bf16, fp8 = _arm(task, call, False), _arm(task, call, True)
            try:
                with kb.card():
                    ref = task.contract.baseline.baseline(**task.api_call(case))["out"]
                    ob, of = bf16(), fp8()
                    ob, of = ob.clone(), of.clone()
                    torch.cuda.synchronize()
            except RuntimeError as error:  # aiter has no kernel for one of the arms here
                notes.append(f"{name} {case}: an arm does not run on aiter: {error}")
                continue
            # both arms against the baseline's output on the same inputs (the baseline is one of them or near)
            notes.append(f"{name} {case}: SNR bf16-act {_snr(ob, ref):.1f} dB, fp8-act {_snr(of, ref):.1f} dB, "
                         f"fp8 vs bf16 {_snr(of, ob):.1f} dB")
            arms = {"a16w4 bf16 activations": bf16, "a8w4 fp8 activations quantized per call": fp8}
            if not control_done:
                arms["a16w4 bf16 activations (again)"] = _arm(task, call, False)
            times = kb.time_arms(task, arms)
            times = {k: kb._at_case(v, case) for k, v in times.items()}
            t = int(kb._case_axes(case)["n_tokens"])
            ax = kb._case_axes(case)
            place = {"op": "fused_moe", "shape": name, **{k: int(v) for k, v in ax.items()}}
            points.append(kb.point(place, times["a8w4 fp8 activations quantized per call"],
                                   times["a16w4 bf16 activations"],
                                   labels=("a8w4 fp8 activations quantized per call", "a16w4 bf16 activations"),
                                   claim=None, original=False, line=32))
            if not control_done:
                points.append(kb.point(place, times["a16w4 bf16 activations (again)"], times["a16w4 bf16 activations"],
                                       labels=("a16w4 bf16 activations (again)", "a16w4 bf16 activations"),
                                       control=True, line=32))
                control_done = True
    return {"points": points, "notes": notes,
            "finding": "same MXFP4 weights, activation dtype only: who wins per shape and token count"}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
