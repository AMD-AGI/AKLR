# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3-Flash's fp8 experts on one rank of an expert-parallel group, and which call of sglang's
aiter runner is that op's (``aiter_runner_arguments``, for the runner's route in
``layers/moe_topk/dsv4_moe_experts_route.py``).

``fp8_moe_experts_ep_shared`` is the same call with the rank's shard of the shared expert added.
The runner's call does not hold the shared expert, which sglang runs in the MoE block around it, so
the block's route (``models/deepseek_v2/api.py``) offers the shard for the length of its experts'
call (``shared_expert``) and the runner's route takes it up (``shared_expert_arguments``)."""

from __future__ import annotations

import contextlib
import weakref
from contextvars import ContextVar
from dataclasses import dataclass

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.layers.moe_fp8_experts.contract import (
    FP8_MOE_EXPERTS_EP,
    FP8_MOE_EXPERTS_EP_SHARED,
)
from aklr.plugins.sglang.models import moe_blocks

__all__ = [
    "aiter_runner_arguments",
    "fp8_moe_experts_ep",
    "fp8_moe_experts_ep_shared",
    "shared_expert",
    "shared_expert_arguments",
]


@api(FP8_MOE_EXPERTS_EP)
def fp8_moe_experts_ep(
    hidden_states,
    topk_weights,
    topk_ids,
    w1,
    w1_scale,
    w2,
    w2_scale,
    ep_size=1,
    swiglu_limit=10.0,
    expert_offset=0,
): ...


@api(FP8_MOE_EXPERTS_EP_SHARED)
def fp8_moe_experts_ep_shared(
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
    ep_size=1,
    swiglu_limit=10.0,
    expert_offset=0,
): ...


@dataclass
class SharedExpertOffer:
    """A MoE block's shard of its shared expert, offered to the block's experts' call: the weights
    as ``fp8_moe_experts_ep_shared`` names them, the shard's SwiGLU clamp, and whether the call
    added the shard to its output (``taken``), which leaves the block nothing to add."""

    weights: dict
    swiglu_limit: float
    taken: bool = False


_offer: ContextVar[SharedExpertOffer | None] = ContextVar("aklr_moe_shared_expert_offer", default=None)


@contextlib.contextmanager
def shared_expert(shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, swiglu_limit):
    """Offer a block's shard of its shared expert to the experts' call made inside."""
    offer = SharedExpertOffer(
        {
            "shared_w1": shared_w1,
            "shared_w1_scale": shared_w1_scale,
            "shared_w2": shared_w2,
            "shared_w2_scale": shared_w2_scale,
        },
        swiglu_limit,
    )
    token = _offer.set(offer)
    try:
        yield offer
    finally:
        _offer.reset(token)


def shared_expert_arguments(arguments: dict) -> tuple[SharedExpertOffer, dict] | None:
    """The offer open around an experts' call of ``arguments`` (``aiter_runner_arguments``) and
    ``fp8_moe_experts_ep_shared``'s arguments with it, or None: no block offers a shard, or its
    shard is clamped at another limit than the experts, which the op clamps at one."""
    offer = _offer.get()
    if offer is None or offer.taken or offer.swiglu_limit != arguments["swiglu_limit"]:
        return None
    routed = ("hidden_states", "topk_weights", "topk_ids", "w1", "w1_scale", "w2", "w2_scale")
    return offer, {
        **{name: arguments[name] for name in routed},
        **offer.weights,
        **{name: value for name, value in arguments.items() if name not in routed},
    }


# expert masks seen to be a rank's block, by id: (the mask, its first expert, its expert count)
_rank_masks: dict[int, tuple[weakref.ref, int, int]] = {}


def _is_rank_block(mask, first: int, count: int) -> bool:
    """Whether ``mask`` marks experts ``[first, first + count)`` and no other. A mask is read once
    (one device sync) and remembered while it lives: sglang's dispatcher builds it at load and
    hands the same tensor to every call. A mask not yet read is never read while a CUDA graph is
    captured; that call stays on sglang."""
    import torch

    seen = _rank_masks.get(id(mask))
    if seen is not None and seen[0]() is mask:
        return seen[1:] == (first, count)
    if mask.is_cuda and torch.cuda.is_current_stream_capturing():
        return False
    held = mask != 0
    block = bool(held[first : first + count].all()) and int(held.sum()) == count
    if not block:
        return False
    key = id(mask)
    _rank_masks[key] = (weakref.ref(mask, lambda _: _rank_masks.pop(key, None)), first, count)
    return True


def aiter_runner_arguments(runner, runner_input, quant_info, hooks) -> dict | None:
    """``fp8_moe_experts_ep``'s arguments for a call of sglang 0.5.23's ``AiterRunnerCore.run``,
    or None when the call is not that op's.

    The op's call is the one GLM-5.3-Flash's experts make at expert parallelism: fp8 experts with
    a scale per 128x128 block, gate and up rows separated, SiLU clamped at ``swiglu_limit``, bf16
    tokens aiter quantizes itself, and an expert mask that is this rank's block of the group's
    experts. No bias, static activation scale, pad, router weight on the input, MORI or dispatcher
    field, output buffer or hook.

    The op takes ``expert_offset`` where aiter takes the mask, so the mask has to be exactly
    experts ``[moe_ep_rank * num_local_experts, + num_local_experts)``. That is what sglang's
    StandardDispatcher builds (``token_dispatcher/standard.py``) with the trivial expert placement
    and no fused shared expert, which ``moe_blocks.runtime_falls_back`` and the config checks
    below hold to; the mask itself is read once per tensor as well (``_is_rank_block``).
    """
    import torch
    from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType

    config = runner.config
    hidden, w1, mask = runner_input.hidden_states, quant_info.w13_weight, quant_info.expert_mask
    if (
        hooks is not None
        or runner_input.quant_type != AiterQuantType.PER_128X128
        or quant_info.fp8_activations
        or not (quant_info.swiglu_limit > 0)
        or quant_info.fused_moe_kwargs != {"gate_mode": "separated"}
        or config.activation != "silu"
        or not config.is_gated
        or config.no_combine
        or config.apply_router_weight_on_input
        or config.gemm1_alpha is not None
        or config.gemm1_clamp_limit is not None
        or quant_info.doweight_stage1
        or quant_info.b13 is not None
        or quant_info.b2 is not None
        or quant_info.a13_scale is not None
        or quant_info.a2_scale is not None
        or quant_info.hidden_pad
        or quant_info.intermediate_pad
        or quant_info.w13_scale is None
        or quant_info.w2_scale is None
        or runner_input.a1_scale is not None
        or runner_input.num_local_tokens is not None
        or runner_input.output is not None
        or runner_input.output_dtype is not None
        or hidden.dtype != torch.bfloat16
        or mask is None
        or w1.dim() != 3
    ):
        return None
    ranks, local = config.moe_ep_size, config.num_local_experts
    if (
        config.num_fused_shared_experts
        or w1.shape[0] != local
        or config.num_experts != ranks * local
        or mask.dim() != 1
        or mask.shape[0] != config.num_experts
        or moe_blocks.runtime_falls_back()
    ):
        return None
    first = config.moe_ep_rank * local
    if not _is_rank_block(mask, first, local):
        return None
    return {
        "hidden_states": hidden,
        "topk_weights": runner_input.topk_weights,
        "topk_ids": runner_input.topk_ids,
        "w1": w1,
        "w1_scale": quant_info.w13_scale,
        "w2": quant_info.w2_weight,
        "w2_scale": quant_info.w2_scale,
        "ep_size": ranks,
        "swiglu_limit": quant_info.swiglu_limit,
        "expert_offset": first,
    }
