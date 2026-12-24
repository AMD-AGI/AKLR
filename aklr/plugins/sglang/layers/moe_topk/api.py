# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import threading

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.moe_topk import (
    dsv4_moe_experts_route,  # noqa: F401
    dsv4_sort_quant_route,  # noqa: F401
)
from aklr.plugins.sglang.layers.moe_topk.contract import (
    DEEPSEEK_V4_ROUTER,
)
from aklr.plugins.sglang.models import moe_blocks

__all__ = [
    "deepseek_v4_router",
    "stage_kimi_k3_aiter_routing",
    "stage_kimi_k3_routing",
    "staged_routing_taken",
]


@api(DEEPSEEK_V4_ROUTER)
def deepseek_v4_router(
    router_logits,
    correction_bias,
    topk_weights,
    topk_ids,
    n_shared,
    renormalize,
    num_token_non_padded=None,
    routed_scaling_factor=1.0,
    shared_scale=1.0,
): ...


@sglang_route("sglang.srt.layers.moe.topk.select_experts", versions=("0.5.23", "1.0.0"))
def _select_experts(
    hidden_states,
    router_logits,
    topk_config,
    *,
    layer_id=None,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
    dynamic_expert_bias=None,
    router_logits_partials=None,
):
    """The routed top-k and the shared columns as one op call, returned as sglang returns them,
    for the router sglang serves on ROCm with aiter's sqrtsoftplus topk_gating and a fused
    shared expert appended globally (DeepSeek-V4); everything else stays on sglang."""
    import torch
    from sglang.srt.layers.moe import topk as sglang_topk

    if _falls_back(sglang_topk, topk_config, num_token_non_padded) or (
        expert_location_dispatch_info is not None
        or dynamic_expert_bias is not None
        # the split-K decode router (rocm_router_gate) reduces the partials first
        or router_logits_partials is not None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    n_shared = topk_config.num_shared_topk_slots
    shape, device = (router_logits.shape[0], topk_config.top_k), router_logits.device
    shared_scale = topk_config.fused_shared_experts_scaling_factor
    out = deepseek_v4_router(
        router_logits=router_logits,
        correction_bias=topk_config.correction_bias,
        topk_weights=torch.empty(shape, dtype=torch.float32, device=device),
        topk_ids=torch.empty(shape, dtype=torch.int32, device=device),
        n_shared=n_shared,
        renormalize=topk_config.renormalize,
        num_token_non_padded=num_token_non_padded,
        routed_scaling_factor=topk_config.routed_scaling_factor,
        shared_scale=1.0 if shared_scale is None else shared_scale,
    )
    if isinstance(out, FallbackReason):
        return out
    topk_weights, topk_ids = out
    # sglang hands its capturer and recorder the routed columns
    routed_ids = topk_ids[:, :-n_shared]
    sglang_topk.capture_routed_experts_if_allowed(topk_config, layer_id, routed_ids)
    sglang_topk.get_global_expert_distribution_recorder().on_select_experts(topk_ids=routed_ids)
    return sglang_topk.StandardTopKOutput(topk_weights, topk_ids, router_logits)


def _falls_back(sglang_topk, config, num_token_non_padded) -> bool:
    """Whether sglang routes this call other than as the op computes it: off ROCm's aiter
    topk_gating with sqrtsoftplus, with the shared experts not appended globally after it, or
    with a later step that rewrites the ids (expert remapping, routing simulation, recorders,
    the unmasked padded rows SGLANG_MORI_NO_PAD_MASK keeps)."""
    if not (sglang_topk._use_aiter and sglang_topk._is_hip) or moe_blocks.runtime_falls_back():
        return True
    n_shared = config.num_shared_topk_slots
    return (
        config.scoring_func != "sqrtsoftplus"
        or config.use_grouped_topk
        or config.torch_native
        or config.custom_routing_function is not None
        or config.correction_bias is None
        or config.routed_scaling_factor is None
        # sqrtsoftplus_log1p and fused_gate_packed_ids need no check: sglang's aiter path with
        # fused shared experts passes neither to topk_gating
        or n_shared <= 0
        or sglang_topk.has_per_rank_fused_shared_slots(n_shared)
        or sglang_topk.is_expert_remapping_enabled()
        or (num_token_non_padded is not None and sglang_topk._skip_hip_pad_mask)
    )


@sglang_route("sglang.kernels.ops.moe.moe_route_radix4.route_radix4", versions=("1.0.0",))
def _route_radix4(scores, bias, topk, renormalize, routed_scaling_factor):
    """route_radix4 (Kimi-K3's router on ROCm below 1024 tokens, which biased_grouped_topk_gpu calls once
    covered() holds) where the layer's fused front staged this call's routing (stage_kimi_k3_routing): that
    routing, as sglang returns it, (weights, ids). Any other call is sglang's."""
    staged = _take_staged("radix4", scores, bias, renormalize, routed_scaling_factor)
    if staged is None:
        return FallbackReason.OUT_OF_CONTRACT
    _STAGED.taken = True
    return staged


@sglang_route("sglang.srt.layers.moe.topk.biased_grouped_topk", versions=("1.0.0",))
def _biased_grouped_topk(
    hidden_states,
    gating_output,
    correction_bias,
    topk,
    renormalize,
    num_expert_group=None,
    topk_group=None,
    num_fused_shared_experts=0,
    routed_scaling_factor=None,
    apply_routed_scaling_factor_on_output=False,
):
    """sglang's top-k (biased_grouped_topk_gpu) where the layer's front staged this call's routing for aiter's
    router (stage_kimi_k3_aiter_routing): that routing, as sglang returns it, (weights, ids). Any other call is
    sglang's."""
    if (
        (num_expert_group or 1) != 1
        or (topk_group or 1) != 1
        or num_fused_shared_experts
        or apply_routed_scaling_factor_on_output
    ):
        return FallbackReason.OUT_OF_CONTRACT
    scaling = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    staged = _take_staged("aiter", gating_output, correction_bias, renormalize, scaling)
    if staged is None or staged[1].shape[1] != topk:
        return FallbackReason.OUT_OF_CONTRACT
    _STAGED.taken = True
    return staged


# the one routing the layer's fused front computed for the route_radix4 call that follows it on its thread:
# (what identifies it, the router columns, (weights, ids)). The columns are held so that no other tensor takes
# their address while the routing is staged. And whether route_radix4 returned the routing staged last.
_STAGED = threading.local()


def stage_kimi_k3_routing(
    router_logits, correction_bias, topk_weights, topk_ids, renormalize, routed_scaling_factor
) -> None:
    """Hand the routing of router_logits by correction_bias, its weights renormalized and scaled as given, to
    the next route_radix4 call of this thread: the layer's kimi_k3_moe_front_shared computed it in the launch
    of its SiTU, or its kimi_k3_moe_fused_front in the launch of the whole front, for logits no launch wrote."""
    _stage(
        "radix4", router_logits, correction_bias, topk_weights, topk_ids, renormalize, routed_scaling_factor
    )


def stage_kimi_k3_aiter_routing(
    router_logits, correction_bias, topk_weights, topk_ids, renormalize, routed_scaling_factor
) -> None:
    """stage_kimi_k3_routing for a routing sglang computes with aiter's biased_grouped_topk: the next
    biased_grouped_topk call of this thread on these scores returns it."""
    _stage(
        "aiter", router_logits, correction_bias, topk_weights, topk_ids, renormalize, routed_scaling_factor
    )


def _stage(
    router, router_logits, correction_bias, topk_weights, topk_ids, renormalize, routed_scaling_factor
):
    _STAGED.taken = False
    _STAGED.routing = (
        _routing_identity(router_logits, correction_bias, renormalize, routed_scaling_factor),
        router_logits,
        (topk_weights, topk_ids),
        router,
    )


def _take_staged(router, scores, bias, renormalize, routed_scaling_factor):
    """The routing staged for ``router``'s top-k when it is these scores' by this bias with this normalization and
    scale, on the stream it was computed on, else None; either way that stage is emptied, so that a routing is
    never returned to a later call."""
    staged = getattr(_STAGED, "routing", None)
    # one staged for the other top-k is left: aiter's branch of biased_grouped_topk calls route_radix4 itself
    if staged is None or staged[3] != router:
        return None
    _STAGED.routing = None
    identity, _, routing, _ = staged
    if identity == _routing_identity(scores, bias, renormalize, routed_scaling_factor):
        return routing
    return None


def staged_routing_taken() -> bool:
    """Whether route_radix4 returned the routing this thread staged last to the call it was staged for, asked
    once: what a caller that staged a routing for logits no launch wrote (kimi_k3_moe_fused_front's) asks before
    it goes on."""
    taken, _STAGED.taken = getattr(_STAGED, "taken", False), False
    return taken


def _routing_identity(scores, bias, renormalize, routed_scaling_factor):
    """The scores and the bias as views (address, shape, strides, dtype: two views at one address can read
    different logits), the weights' normalization and scale, and the stream the call is on: a call on another
    stream could read the weights and ids before they are written."""
    import torch

    stream = torch.cuda.current_stream(scores.device).cuda_stream if scores.is_cuda else None
    return (
        *((t.data_ptr(), tuple(t.shape), t.stride(), t.dtype) for t in (scores, bias)),
        bool(renormalize),
        float(routed_scaling_factor),
        stream,
    )
