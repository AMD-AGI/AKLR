"""Shared pieces of this order's checks: the SiTUv2 MoE task at any token count, plan overrides of the delivered
FlyDSL kernels (no source change: the kernels' own ``forward(plan=...)`` and stage-2 dispatcher knobs), and an
accuracy check against a reference arm."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl"
# inter 3072, 112 local experts of 896, top-16, model dim 3584, expert mask (EP8): MXFP8 x MXFP4, stage 2 = down GEMM
D536 = (f"{IMPLS}/fused_moe_situv2_has_expert_mask_act_quant8_gate_up_interleaved_model_dim3584_n_experts112_topk16_"
        "inter_dim3072_global_experts896/d536d92628851ec1.json")
# inter 384, 896 experts, top-16 (TP8): E19's kernel (capped sort of 16 routes per 32-row block at <= 32 tokens)
B170 = (f"{IMPLS}/fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
        "b170772dab5a90d6.json")
DROP = ("activation", "quant_type", "doweight_stage1", "gate_mode", "act_quant", "out_dtype")


def task(template, tokens):
    """kb.schema_text keeps no scalars; the SiTUv2 betas are workload scalars, so the schema is narrowed here."""
    raw = json.loads(Path(template).read_text())
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def load(template):
    return kb.load_dir(kb.unpack_impl(template))


def plan_arm(mod, tokens, inter, block_m=None, stage1=None, **stage2):
    """The delivered kernel with its plan changed: sort unit ``block_m``, stage-1 knobs, stage-2 knobs."""
    def run(**kw):
        bm, st1, st2 = mod._plan(tokens, inter)
        for key in DROP:
            kw.pop(key)
        return mod.forward(plan=(block_m or bm, stage1 or st1, dict(st2, **stage2)), **kw)
    return run


def gemm2_arm(mod, **override):
    """The delivered kernel with the stage-2 dispatcher's arguments overridden (for the fold path, whose stage-2
    tile is set inside ``forward``)."""
    original = mod.mxfp4_moe_gemm2

    def run(**kw):
        mod.mxfp4_moe_gemm2 = lambda **k: original(**{**k, **override})
        try:
            return mod.run(**kw)
        finally:
            mod.mxfp4_moe_gemm2 = original
    return run


def snr_against(task_, case, run, reference_run):
    """SNR (dB) of ``run``'s out against ``reference_run``'s out on the same inputs."""
    import torch

    with kb.card():
        call = task_.kernel_call(case)
        reference_run(**call)
        torch.cuda.synchronize()
        ref = call["out"].double().clone()
        call["out"].zero_()
        run(**call)
        torch.cuda.synchronize()
        got = call["out"].double()
    noise = float(((got - ref) ** 2).sum())
    if not math.isfinite(noise) or not bool(torch.isfinite(got).all()):
        return -math.inf  # non-finite output: wrong
    return math.inf if noise == 0 else 10 * math.log10(float((ref * ref).sum()) / noise)
