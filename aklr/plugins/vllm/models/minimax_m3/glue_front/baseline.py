# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for the stretch at the call's rows. At its decode glue's FlyDSL widths (``decode.WIDTHS``: 24-192
rows, a step of 8) on its kernel's 4 ranks and constants (eps, routed scale, hidden size, experts, top-k), the glue's
one launch (``DecodeGlue.launch`` where the image's aiter has no fused op: the FlyDSL kernel, ``glue/kernel.py``).
At any other rows vLLM has no glue width and runs the stretch op by op: the all-reduce of the partial on vLLM's own
TP group, the residual add, Gemma's RMSNorm and its MXFP8 copy (``gemma_fused_add_rmsnorm_mxfp8_and_bf16``,
``models/minimax_m3/amd/ops``), the float32 router (``GateLinear``'s), aiter's biased grouped top-k with one group
(the glue's routes: sigmoid with the bias for the selection, renormalized, the routed scale in the weights), aiter's
moe_sorting (which zeroes the MoE buffer). The outputs are vLLM's own tensors, returned as they are: the callers'
buffers (``outs``) are not written, as vLLM's path does not write them."""

from aklr.plugins.vllm.models.minimax_m3.tp_store import vllm_tp
from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline

__all__ = ["MinimaxM3GlueFrontBaseline"]

_OUTPUTS = (
    "residual_out",
    "normed",
    "x_q",
    "x_scale",
    "topk_ids",
    "topk_weights",
    "sorted_ids",
    "sorted_weights",
    "sorted_expert_ids",
    "num_valid_ids",
    "moe_buf",
)
# the glue's buffers of a width (vLLM's _Width) holding the outputs, in _OUTPUTS' order
_FIELDS = ("res_out", "xn", "xq", "xsc", "ids", "w", "sids", "sw", "seids", "nv", "moe_buf")
# vLLM's decode glue set up at one FlyDSL width, by (device, width)
_GLUES: dict = {}


def _flydsl_glue(tp_size, device, rows, eps, scale, hidden, experts, topk):
    """vLLM's decode glue where vLLM launches it for the call (its FlyDSL widths and kernel constants), else None. Set
    up at the call's width alone (its kernel compiled, its peer buffer made) by the first call of the width
    (collective: every rank's, at the same point), through its FlyDSL setup itself: ``DecodeGlue.setup`` is the AKLR
    glue route's."""
    try:
        from vllm.models.minimax_m3.amd.glue import decode
        from vllm.models.minimax_m3.amd.glue import kernel as k
    except ImportError:
        return None
    constants = (k.TP, k.HIDDEN, k.EXPERTS, k.TOPK, k.ROUTED_SCALE)
    if rows not in decode.WIDTHS or (tp_size, hidden, experts, topk, scale) != constants:
        return None
    if abs(eps - k.EPS) > k.EPS * 2.0**-20:  # the schema's float32 eps against the kernel's
        return None
    if (device, rows) not in _GLUES:
        from vllm.distributed import get_tp_group

        glue = decode.DecodeGlue((rows,), get_tp_group(), device)
        glue._setup_flydsl()
        _GLUES[device, rows] = glue
    return _GLUES[device, rows]


class MinimaxM3GlueFrontBaseline(VllmTpBaseline):
    def baseline(
        self,
        *,
        part,
        residual,
        norm_weight,
        router_weight,
        correction_bias,
        tp_size=4,
        eps=1e-6,
        routed_scaling_factor=2.0,
        **outs,
    ):
        """vLLM's outputs of the stretch."""
        import torch

        from aklr.plugins.vllm.models.minimax_m3.glue_front.reference import BLOCK as block_size
        from aklr.plugins.vllm.models.minimax_m3.glue_front.reference import TOPK as topk

        all_reduce, _ = vllm_tp(tp_size, part.device, "vLLM's glue front")
        rows, hidden = part.shape
        experts = router_weight.shape[0]
        glue = _flydsl_glue(tp_size, part.device, rows, eps, routed_scaling_factor, hidden, experts, topk)
        if glue is not None:
            b = glue.bufs[rows]
            args = (part.contiguous(), residual.contiguous(), norm_weight, router_weight, correction_bias)
            b.compiled(*glue._args(b, *args, 1))
            result = {name: getattr(b, field) for name, field in zip(_OUTPUTS, _FIELDS)}
        else:
            try:
                from aiter import biased_grouped_topk
                from aiter.fused_moe import moe_sorting  # vLLM's sort's (glue/aiter_moe.py)
                from vllm.models.minimax_m3.amd.ops import gemma_fused_add_rmsnorm_mxfp8_and_bf16
            except ImportError as e:
                raise NotImplementedError("vLLM's glue front needs vLLM's MiniMax-M3 and aiter") from e
            x_q, x_scale, normed, residual_out = gemma_fused_add_rmsnorm_mxfp8_and_bf16(
                all_reduce(part), residual, norm_weight, eps
            )
            logits = torch.nn.functional.linear(normed.float(), router_weight)
            topk_weights = torch.empty((rows, topk), dtype=torch.float32, device=part.device)
            topk_ids = torch.empty((rows, topk), dtype=torch.int32, device=part.device)
            biased_grouped_topk(
                logits, correction_bias, topk_weights, topk_ids, 1, 1, True, routed_scaling_factor
            )
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = moe_sorting(
                topk_ids, topk_weights, experts, hidden, torch.bfloat16, block_size=block_size
            )
            result = dict(
                zip(
                    _OUTPUTS,
                    (residual_out, normed, x_q, x_scale, topk_ids, topk_weights, sorted_ids, sorted_weights,
                     sorted_expert_ids, num_valid_ids, moe_buf),
                )
            )  # fmt: skip
        return result
