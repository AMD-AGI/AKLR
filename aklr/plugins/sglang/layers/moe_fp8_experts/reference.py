# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in fp32: every input decoded to fp32 and nothing rounded or
quantized in between (the kernels' bf16 and fp8 steps are theirs) but what the checkpoint's FP8
scheme quantizes: an fp8 linear's input (_fp8_linear). The clamp is the model's (sglang's
glm5_next.swiglu_clamped) and aiter's (fused_moe.torch_moe_stage1 for Silu with a swiglu_limit):
gate and up are clamped, then the SiLU is taken."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["Fp8MoeExpertsEpReference", "Fp8MoeExpertsEpSharedReference"]

_FP8_BLOCK = 128


def _fp8_linear(x, weight, scale):
    """x weight^T of an fp8 weight [n, k] with its scale per 128 x 128 block, x taken as the
    checkpoint's FP8 scheme quantizes it (sglang's fp8 MoE on aiter, per_128x128): in bf16,
    then each 1 x 128 group in fp8 at a scale of its amax / 448 (1 for a group of zeros)."""
    n, k = weight.shape
    block_scale = scale.repeat_interleave(_FP8_BLOCK, 0)[:n]
    weight = weight * block_scale.repeat_interleave(_FP8_BLOCK, 1)[:, :k]
    fp8 = torch.float8_e4m3fn
    groups = x.bfloat16().float().unflatten(-1, (-1, _FP8_BLOCK))
    group_scale = groups.abs().amax(-1, keepdim=True) / torch.finfo(fp8).max
    group_scale = torch.where(group_scale == 0, torch.ones_like(group_scale), group_scale)
    x = ((groups / group_scale).to(fp8).float() * group_scale).flatten(-2)
    return x @ weight.T


def _clamped_swiglu(gate_up, limit):
    """silu(gate) * up of the halves of ``gate_up``, gate held to at most ``limit`` and up within
    +/- ``limit`` first."""
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


class Fp8MoeExpertsEpReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        topk_weights,
        topk_ids,
        w1,
        w1_scale,
        w2,
        w2_scale,
        swiglu_limit,
        expert_offset,
        **_,
    ):
        """Each token's routes to the experts this rank holds, ids expert_offset to
        expert_offset + n_experts - 1 (w1's index: the id less expert_offset), both linears of
        each an fp8 one (_fp8_linear) around the clamped SwiGLU, weighed and summed; the routes to
        the other ranks' experts add nothing."""
        out = _routed(
            hidden_states, topk_weights, topk_ids, w1, w1_scale, w2, w2_scale, swiglu_limit, expert_offset
        )
        return {"out": out.to(hidden_states.dtype)}


def _expert(x, w1, w1_scale, w2, w2_scale, limit):
    """One expert on the fp32 rows ``x``: both linears fp8 ones around the clamped SwiGLU."""
    gate_up = _fp8_linear(x, w1.float(), w1_scale.float())
    return _fp8_linear(_clamped_swiglu(gate_up, limit), w2.float(), w2_scale.float())


def _routed(hidden_states, topk_weights, topk_ids, w1, w1_scale, w2, w2_scale, limit, expert_offset):
    """The routed experts' weighed sum per token, in fp32."""
    x, weights = hidden_states.float(), topk_weights.float()
    local = topk_ids.long() - expert_offset
    out = torch.zeros_like(x)
    for e in local.unique().tolist():
        if not 0 <= e < w1.shape[0]:
            continue
        tokens, slots = (local == e).nonzero(as_tuple=True)
        down = _expert(x[tokens], w1[e], w1_scale[e], w2[e], w2_scale[e], limit)
        out.index_add_(0, tokens, weights[tokens, slots, None] * down)
    return out


class Fp8MoeExpertsEpSharedReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        topk_weights,
        topk_ids,
        w1,
        w1_scale,
        w2,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        swiglu_limit,
        expert_offset,
        **_,
    ):
        """Fp8MoeExpertsEpReference's sum, and on every token the shared expert's shard at weight
        1: an expert of the same form (_expert) on shared_w1 and shared_w2. Summed in fp32."""
        out = _routed(
            hidden_states, topk_weights, topk_ids, w1, w1_scale, w2, w2_scale, swiglu_limit, expert_offset
        )
        out += _expert(
            hidden_states.float(), shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, swiglu_limit
        )
        return {"out": out.to(hidden_states.dtype)}
