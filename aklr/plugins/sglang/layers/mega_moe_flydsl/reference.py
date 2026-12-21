# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in fp32: every input decoded to fp32 and nothing rounded in between
but the router's logits (to hidden_states' dtype), each expert GEMM's input (to MXFP8) and the gated
product before it (to hidden_states' dtype)."""

import torch
import torch.nn.functional as F

from aklr.core.contract.reference import DistOpReference
from aklr.core.contract.semantics import rounded_to_bfloat16, to_float32
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight, mxfp8
from aklr.plugins.sglang.layers.moe_topk.reference import DeepseekV4RouterReference

__all__ = ["DeepseekV4MegaMoeBlockReference"]

_BLOCK = 32


def _fp8_weight(weight, scale):
    """An fp8 e4m3 weight in float32, dequantized by its e8m0 scale per 32 values."""
    return to_float32(weight, "float8_e4m3fn") * to_float32(scale, "float8_e8m0").repeat_interleave(
        _BLOCK, dim=-1
    )


def _swiglu_expert(x, w1, w2, limit, dtype):
    """down(silu(min(gate, limit)) * clamp(up, -limit, limit)) on MXFP8 inputs; w1 holds the gate rows,
    then the up rows."""
    gate, up = (mxfp8(x) @ w1.T).chunk(2, dim=-1)
    gated = F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
    return mxfp8(gated.to(dtype).float()) @ w2.T


class DeepseekV4MegaMoeBlockReference(DistOpReference):
    def reference(self, calls, rank):
        """Rank ``rank``'s tokens: each routed as deepseek_v4_router@1.0 routes it on the router's logits
        rounded to bf16 (aiter's topk_gating: ties as its wave64 kernel ranks them), mapped through this
        rank's dispatch_map, through the physical experts of the whole group (physical expert ``p``: local
        expert ``p % n_experts`` of rank ``p // n_experts``), weighed and summed; rows at or past
        num_token_non_padded take none. Plus this rank's shared expert on every row."""
        call = calls[rank]
        hidden_states, n_experts = call["hidden_states"], call["w1"].shape[0]
        limit, dtype = float(call.get("swiglu_limit", 10.0)), hidden_states.dtype
        x = hidden_states.float()
        logits = rounded_to_bfloat16(x @ call["router_weight"].float().T)
        n_tokens, topk = x.shape[0], int(call.get("topk", 6))
        routing = DeepseekV4RouterReference().reference(
            router_logits=logits,
            correction_bias=call["correction_bias"],
            topk_ids=torch.empty((n_tokens, topk + 1), dtype=torch.int32, device=x.device),
            n_shared=1,
            renormalize=True,
            routed_scaling_factor=float(call.get("routed_scaling_factor", 1.0)),
            shared_scale=1.0,
        )
        # the routed columns, then the physical experts
        ids = call["dispatch_map"].long()[routing["topk_ids"][:, :topk].long()]
        weights = routing["topk_weights"][:, :topk].float()
        real = torch.arange(n_tokens, device=x.device) < call["num_token_non_padded"].reshape(()).long()
        out = _swiglu_expert(
            x,
            _fp8_weight(call["shared_w1"], call["shared_w1_scale"][0]),
            _fp8_weight(call["shared_w2"], call["shared_w2_scale"][0]),
            limit,
            dtype,
        )
        for expert in ids[real].unique().tolist():
            owner, local = divmod(expert, n_experts)
            tokens, slots = ((ids == expert) & real[:, None]).nonzero(as_tuple=True)
            owner_call = calls[owner]
            w1 = mxfp4_weight(owner_call["w1"][local], owner_call["w1_scale"][local]).to(x.device)
            w2 = mxfp4_weight(owner_call["w2"][local], owner_call["w2_scale"][local]).to(x.device)
            down = _swiglu_expert(x[tokens], w1, w2, limit, dtype)
            out.index_add_(0, tokens, weights[tokens, slots, None] * down)
        return {"out": out.to(dtype)}
