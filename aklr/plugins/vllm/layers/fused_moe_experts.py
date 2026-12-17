# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route: vLLM's aiter MoE experts on MXFP4 weights vLLM padded, as one ``fused_moe`` call told the padding
(DeepSeek-V4.1-Flash at TP4: 2304 / 4 = 576 columns an expert, stored as 640).

vLLM pads each rank's intermediate size to aiter's alignment with zeros. On bias-less W4A16 experts vLLM
0.35.0 tells aiter no padding (``rocm_aiter_fused_experts``; DeepSeek-V4.1's ``experts_intermediate_pad``):
told, the FlyDSL stage 1 of the AITER it serves on leaves the padded columns unwritten (ROCm/aiter#6598,
open at the pinned 1bba3f6f), so the padding is computed with the rest. AKLR's ``fused_moe`` takes it as
``intermediate_pad``, and its kernels for it neither read the padded weights nor compute their columns. The
padding cannot reach the op through aiter: a call the aiter provider declined would reach that stage 1.
So against the rule of ``hook.py`` the route takes the vLLM function that calls aiter, hands the call to
the op told the padding, and leaves a call the op declines to vLLM, which tells aiter no padding as before.

Taken: MXFP4 W4A16 experts with gate and up rows interleaved, SiLU, every expert on this rank, no bias, no
activation scale, no shared expert fused, the hidden size unpadded, and the intermediate size padded by at
least aiter's 64 columns (rounded down to them, as vLLM rounds what it tells aiter). A call without padding
is aiter's call, which the aiter provider serves.
"""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter.provider.fused_moe.api import fused_moe
from aklr.plugins.vllm.hook import vllm_route

__all__: list[str] = []

_MOE = "vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe"


@vllm_route(f"{_MOE}.AiterExperts.apply", f"{_MOE}.rocm_aiter_fused_experts", versions=("0.35.0",))
def _rocm_aiter_fused_experts(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    moe_config,
    quant_type,
    activation=None,
    apply_router_weight_on_input=False,
    expert_mask=None,
    quant_config=None,
    a1q_scale=None,
    num_local_tokens=None,
    output_dtype=None,
    moe_sorting_dispatch_policy=0,
    gate_mode_override=None,
    bias1=None,
    bias2=None,
    q_dtype_a=None,
    shared_w1=None,
    shared_w2=None,
    shared_w1_scale=None,
    shared_w2_scale=None,
    shared_expert_id=-1,
):
    """The experts' output, from AKLR's ``fused_moe`` told the padding; a reason vLLM computes the call."""
    stored, own = (
        moe_config.intermediate_size_per_partition,
        moe_config.intermediate_size_per_partition_unpadded,
    )
    pad = (stored - own) // 64 * 64
    if (
        pad == 0
        or quant_config is None
        or not quant_config.use_mxfp4_w4a16
        or gate_mode_override != "interleave"
        or activation.value != "silu"
        or hidden_states.shape[-1] != moe_config.hidden_dim_unpadded
        or any(
            t is not None
            for t in (expert_mask, num_local_tokens, a1q_scale, quant_config.a1_scale, quant_config.a2_scale)
            + (bias1, bias2, q_dtype_a, shared_w1, shared_w2)
        )
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return fused_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights.to(torch.float32),
        topk_ids=topk_ids.to(torch.int32),
        activation="silu",
        quant_type="per_1x32",
        doweight_stage1=apply_router_weight_on_input,
        w1_scale=quant_config.w1_scale,
        w2_scale=quant_config.w2_scale,
        swiglu_limit=moe_config.swiglu_limit,
        gate_mode="interleave",
        out_dtype=output_dtype,
        intermediate_pad=pad,
    )
