# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mega_moe_flydsl.contract import DEEPSEEK_V4_MEGA_MOE_BLOCK

__all__ = ["deepseek_v4_mega_moe_block"]

# sglang's DeepSeek-V4 router: 384 routed experts
_N_ROUTED = 384


@api(DEEPSEEK_V4_MEGA_MOE_BLOCK)
def deepseek_v4_mega_moe_block(
    hidden_states,
    router_weight,
    correction_bias,
    dispatch_map,
    num_token_non_padded,
    w1,  # [local experts, 2 * inter_dim, model_dim], fp4x2, gate-up interleaved
    w1_scale,
    w2,  # [local experts, model_dim, inter_dim], fp4x2
    w2_scale,
    shared_w1,  # [2 * inter_dim, model_dim] fp8, (16, 16)-shuffled
    shared_w1_scale,
    shared_w2,  # [model_dim, inter_dim] fp8, (16, 16)-shuffled
    shared_w2_scale,
    topk,
    ep_size,
    capacity,
    routed_scaling_factor=1.0,
    swiglu_limit=10.0,
    out_dtype=None,
    out=None,
): ...


@sglang_route("sglang.srt.layers.moe.mega_moe_flydsl.forward_mega_moe", versions=("1.0.0",))
def _forward_mega_moe(moe, hidden_states, forward_batch=None, input_ids_global=None):
    """The DeepSeek-V4 MoE block on aiter's MegaMoE at the decode (fixed-slot) capacity, its router and
    shared expert included, as one op call on every rank of the expert-parallel group; a rank with no
    tokens calls it on one padded row, as sglang's idle ranks run MegaMoE on a dummy row.

    The ranks exchange inside the op's launches, on the op's own MegaMoEV2 instance, so every rank must
    take the same branch: the route decides from the step kind (sglang's _select_mtpr), the layer and
    the server's configuration alone, and the op's key does not hold the row count. Everything else
    (prefill and its capacity, the hash-routed layers, a recorder that records decode steps, dynamic
    EPLB dispatch, other quant modes) runs sglang's forward_mega_moe."""
    mega_moe_flydsl = _sglang_mega_moe()
    arguments = _block_arguments(mega_moe_flydsl, moe, hidden_states, forward_batch)
    if arguments is None:
        return FallbackReason.OUT_OF_CONTRACT
    # the op's MegaMoEV2 allocates its buffers on mori's heap over the EP group
    mega_moe_flydsl._ensure_mori_shmem()
    out = deepseek_v4_mega_moe_block(**arguments)
    if isinstance(out, FallbackReason):
        return out
    return out[: hidden_states.shape[0]]


def _sglang_mega_moe():
    """sglang's aiter MegaMoE adapter, whose capacity choice and mori setup the route follows."""
    import importlib

    return importlib.import_module("sglang.srt.layers.moe.mega_moe_flydsl")


def _block_arguments(mega_moe_flydsl, moe, hidden_states, forward_batch) -> dict | None:
    """The op's arguments for this call, or None where sglang computes the block otherwise."""
    import torch

    capacity = _decode_capacity(mega_moe_flydsl, forward_batch)
    if (
        capacity is None
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_states.dim() != 2
        or _block_falls_back(moe)
    ):
        return None
    shared = _shared_weights(moe.shared_experts)
    if shared is None:
        return None
    (shared_w1, shared_w1_scale), (shared_w2, shared_w2_scale) = shared
    routing, experts = moe.topk.topk_config, moe.experts
    num_token_non_padded, dispatch_info = moe.topk.routing_inputs()
    dispatch_map = _dispatch_map(dispatch_info, hidden_states.device)
    if dispatch_map is None:
        return None
    n_tokens = hidden_states.shape[0]
    if n_tokens == 0:
        # sglang's idle rank: one row, sent nowhere (the op's padded rows)
        hidden_states = hidden_states.new_ones((1, hidden_states.shape[1]))
        num_token_non_padded = torch.zeros((1,), dtype=torch.int32, device=hidden_states.device)
    elif num_token_non_padded is None:
        num_token_non_padded = torch.full((1,), n_tokens, dtype=torch.int32, device=hidden_states.device)
    elif num_token_non_padded.dtype != torch.int32:
        # one dtype on every rank: the op's key holds it
        num_token_non_padded = num_token_non_padded.to(torch.int32)
    return {
        "hidden_states": hidden_states,
        "router_weight": moe.gate.weight,
        "correction_bias": routing.correction_bias,
        "dispatch_map": dispatch_map,
        "num_token_non_padded": num_token_non_padded,
        "w1": experts._mega_w1,
        "w1_scale": experts._mega_w1_scale,
        "w2": experts._mega_w2,
        "w2_scale": experts._mega_w2_scale,
        "shared_w1": shared_w1,
        "shared_w1_scale": shared_w1_scale,
        "shared_w2": shared_w2,
        "shared_w2_scale": shared_w2_scale,
        "topk": routing.top_k,
        "ep_size": mega_moe_flydsl._ep_rank_world()[1],
        "capacity": capacity,
        "routed_scaling_factor": routing.routed_scaling_factor,
        "swiglu_limit": float(moe.config.swiglu_limit),
    }


def _decode_capacity(mega_moe_flydsl, forward_batch) -> int | None:
    """The fixed-slot capacity this step runs MegaMoE at, else None: sglang's decode capacity
    (SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR), which it picks from the step kind on every rank alike."""
    if mega_moe_flydsl._is_gfx1250:
        return None
    decode = mega_moe_flydsl._decode_mtpr()
    if not decode or mega_moe_flydsl._select_mtpr(forward_batch) != decode:
        return None
    return decode


def _block_falls_back(moe) -> bool:
    """Whether sglang routes or computes this layer's block other than as the op does: the hash-routed
    layers, a fused or absent shared expert, the routed scaling factor outside the top-k weights, a
    router other than aiter's sqrtsoftplus topk_gating with renormalization, experts not in MegaMoE's
    a8w4 layout, or a recorder that records this step's experts."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat, _use_aiter
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    if (
        moe.is_hash
        or moe.num_fused_shared_experts != 0
        or getattr(moe, "shared_experts", None) is None
        or not moe.routed_scaling_factor_fused_in_topk
        or not getattr(moe.experts, "_mega_moe_weights_built", False)
        or (envs.SGLANG_AMD_FLYDSL_MEGA_QUANT.get() or "a8w4") != "a8w4"
        or not moe.gate.is_deepseek_v4
        or moe.gate.e_score_correction_bias_vl is not None
        or moe.gate.weight.dtype != _bf16()
        or moe.experts.num_experts != _N_ROUTED
        or get_exec().deterministic.enable_deterministic_inference
        or _records_decode()
        or float(getattr(moe.config, "swiglu_limit", 0.0) or 0.0)
        != float(moe.shared_experts.swiglu_limit or 0.0)
        or not isinstance(moe.topk, TopK)
        or moe.topk.enable_waterfill
        or envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        or envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    ):
        return True
    cfg = moe.topk.topk_config
    return not (
        cfg.scoring_func == "sqrtsoftplus"
        and not cfg.use_grouped_topk
        and cfg.custom_routing_function is None
        and cfg.num_shared_topk_slots == 0
        and cfg.renormalize
        and cfg.routed_scaling_factor is not None
        and not cfg.sqrtsoftplus_log1p
        and not cfg.fused_gate_packed_ids
        and cfg.output_format == TopKOutputFormat.STANDARD
        and cfg.correction_bias is not None
        and cfg.correction_bias.is_contiguous()
        and not (cfg.allow_routed_experts_capture and get_global_experts_capturer() is not None)
        and _use_aiter
    )


def _bf16():
    import torch

    return torch.bfloat16


def _records_decode() -> bool:
    """Whether sglang's expert distribution recorder may count a decode step's experts, which the op
    does not hand it: only its MegaMoE prefill-only mode (SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY) never
    records a decode, verify or graph step."""
    from sglang.srt.eplb.expert_distribution import (
        _ExpertDistributionRecorderNoop,
        get_global_expert_distribution_recorder,
        megamoe_prefill_only_recorder_enabled,
    )

    recorder = get_global_expert_distribution_recorder()
    return not (
        isinstance(recorder, _ExpertDistributionRecorderNoop) or megamoe_prefill_only_recorder_enabled()
    )


def _dispatch_map(dispatch_info, device):
    """The logical-to-physical map sglang's select_experts applies here (the static EPLB map when its
    remapping is on), the identity when it applies none; None for the dynamic dispatch algorithms."""
    from sglang.srt.layers.moe.topk import is_expert_remapping_enabled

    if dispatch_info is not None and is_expert_remapping_enabled():
        if dispatch_info.ep_dispatch_algorithm != "static":
            return None
        dispatch_map = dispatch_info.partial_logical_to_rank_dispatch_physical_map
        if dispatch_map is None or dispatch_map.dim() != 1 or not dispatch_map.is_contiguous():
            return None
        return dispatch_map
    return _identity_map(device)


_IDENTITY_MAPS = {}


def _identity_map(device):
    import torch

    if device not in _IDENTITY_MAPS:
        # int64, as sglang's static map, so that both serve under one key
        _IDENTITY_MAPS[device] = torch.arange(_N_ROUTED, dtype=torch.int64, device=device)
    return _IDENTITY_MAPS[device]


def _shared_weights(shared_experts):
    """((gate_up fp8, its 1 x 32 e8m0 scale), (down fp8, its scale)) as the op takes them: sglang's
    (16, 16)-shuffled fp8 weights, their 128 x 128 power-of-two block scales repeated per 1 x 32 in
    aiter's shuffle_scale_a16w4 layout. Built once a linear, outside a graph capture; None for weights
    in another format."""
    gate_up = _cached_scale(shared_experts.gate_up_proj, gate_up=True)
    down = _cached_scale(shared_experts.down_proj, gate_up=False)
    if gate_up is None or down is None:
        return None
    return (shared_experts.gate_up_proj.weight, gate_up), (shared_experts.down_proj.weight, down)


_SCALE_ATTR = "_aklr_mega_moe_block_scale"


def _cached_scale(linear, *, gate_up):
    import torch

    if _SCALE_ATTR not in linear.__dict__:
        if torch.cuda.is_current_stream_capturing():
            return None  # every rank warms up outside the capture first
        linear.__dict__[_SCALE_ATTR] = _e8m0_scale(linear, gate_up)
    return linear.__dict__[_SCALE_ATTR]


def _e8m0_scale(linear, gate_up):
    """The 1 x 32 e8m0 scale of a (16, 16)-shuffled 128 x 128 block-fp8 linear whose block scales are
    powers of two, in aiter's shuffle_scale_a16w4 layout; else None. Synchronizes the device."""
    import torch

    weight, scale = linear.weight, getattr(linear, "weight_scale_inv", None)
    if not (getattr(linear, "aiter_bpreshuffled", False) or getattr(weight, "is_shuffled", False)):
        return None
    if scale is None or weight.dtype != torch.float8_e4m3fn or weight.dim() != 2:
        return None
    n, k = weight.shape
    blocks = scale.data.float().contiguous()
    if tuple(blocks.shape) != (n // 128, k // 128) or n % 128 or k % 256:
        return None
    bits = blocks.view(torch.int32)
    exponents = (bits >> 23) & 0xFF
    if not bool(((blocks > 0) & ((bits & 0x7FFFFF) == 0) & (exponents > 0) & (exponents < 0xFF)).all()):
        return None
    from aiter.ops.shuffle import shuffle_scale_a16w4

    full = exponents.to(torch.uint8).repeat_interleave(128, dim=0).repeat_interleave(4, dim=1)
    return shuffle_scale_a16w4(full.contiguous(), 1, gate_up).contiguous().view(torch.uint8)
