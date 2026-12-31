# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's MoE router on sglang 1.0.0's ROCm path as one op call: the router GEMM (MoEGate.forward's
aiter_dsv3_router_gemm) and the top-k (select_experts' sqrtsoftplus topk_gating with the shared experts
appended), which sglang runs as two launches with the [n_tokens, n_experts] logits between them.

DeepseekV2MoE.forward_normal asks ``deepseek_v2_hip_moe.forward_gate`` for the logits, then hands them to its
TopK. Where both steps would run the op's math, the route on forward_gate computes the routing with
``deepseek_v4_router_gate``, stages it, and returns a stand-in for the logits that no launch writes: nothing
on this path reads them but the TopK (sglang's aiter runner takes the routing). The route on
``TopK.forward_cuda`` returns the staged routing for those logits, as select_experts returns it. Every other
call is sglang's, and AKLR's route on select_experts (``moe_topk``'s) stays as it is."""

from __future__ import annotations

import threading

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsv4_router_gate.contract import DEEPSEEK_V4_ROUTER_GATE
from aklr.plugins.sglang.layers.moe_topk import api as moe_topk_api

__all__ = ["clear_staged", "deepseek_v4_router_gate"]

_VERSIONS = ("1.0.0",)


@api(DEEPSEEK_V4_ROUTER_GATE)
def deepseek_v4_router_gate(
    hidden_states,
    gate_weight,
    correction_bias,
    topk_weights,
    topk_ids,
    n_shared,
    renormalize,
    num_token_non_padded=None,
    routed_scaling_factor=1.0,
    shared_scale=1.0,
): ...


@sglang_route("sglang.srt.models.deepseek_common.amd.deepseek_v2_hip_moe.forward_gate", versions=_VERSIONS)
def _forward_gate(moe, hidden_states, gemm_output_zero_allocator, *, fused_gate):
    """forward_gate of a DeepseekV2MoE whose gate is aiter's router GEMM and whose TopK is the sqrtsoftplus
    top-k with the shared experts fused (DeepSeek-V4 on ROCm): the routing as one op call, staged for the
    TopK, and (stand-in logits, None) as sglang returns (logits, no split-K partials). The outputs are
    allocated where forward_cuda allocates select_experts' outputs: inside use_symmetric_memory of the TP
    group, disabled unless is_allocation_symmetric()."""
    import torch
    from sglang.srt.layers.moe import topk as sglang_topk

    topk = getattr(moe, "topk", None)
    if not _gate_routes(moe, topk, hidden_states, fused_gate, sglang_topk):
        return FallbackReason.OUT_OF_CONTRACT
    # what forward_cuda resolves for forward_normal's call, which passes neither
    num_token_non_padded, dispatch_info = topk._resolve_routing_inputs(None, None)
    config = topk.topk_config
    # as forward_cuda sets it before select_experts, which _falls_back checks against: a native call before
    # this one left it set
    config.torch_native = False
    if dispatch_info is not None or moe_topk_api._falls_back(sglang_topk, config, num_token_non_padded):
        return FallbackReason.OUT_OF_CONTRACT
    gate_weight = moe.gate.weight.detach()
    shape, device = (hidden_states.shape[0], config.top_k), hidden_states.device
    with sglang_topk.use_symmetric_memory(
        sglang_topk.get_parallel().tp_group, disabled=not sglang_topk.is_allocation_symmetric()
    ):
        topk_weights = torch.empty(shape, dtype=torch.float32, device=device)
        topk_ids = torch.empty(shape, dtype=torch.int32, device=device)
    shared_scale = config.fused_shared_experts_scaling_factor
    out = deepseek_v4_router_gate(
        hidden_states=hidden_states,
        gate_weight=gate_weight,
        correction_bias=config.correction_bias,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        n_shared=config.num_shared_topk_slots,
        renormalize=config.renormalize,
        num_token_non_padded=num_token_non_padded,
        routed_scaling_factor=config.routed_scaling_factor,
        shared_scale=1.0 if shared_scale is None else shared_scale,
    )
    if isinstance(out, FallbackReason):
        return out
    logits = hidden_states.new_empty((hidden_states.shape[0], gate_weight.shape[0]))
    _stage(topk, logits, out)
    return logits, None


def _gate_routes(moe, topk, hidden_states, fused_gate, sglang_topk) -> bool:
    """Whether forward_normal's call runs the op's math: forward_gate reaches MoEGate.forward's aiter router
    GEMM (not the vision top-k, which reads the logits; not a hash MoE; above the rows of sglang's split-K and
    tiny router GEMMs, which sum in float32; a 16-bit weight), and the TopK it hands them to is sglang's,
    dispatched to forward_cuda, with STANDARD output."""
    import torch
    from sglang.srt.models import deepseek_v2

    gate = getattr(moe, "gate", None)
    n_tokens = hidden_states.shape[0]
    return bool(
        fused_gate
        and deepseek_v2._use_aiter
        and not getattr(moe, "is_hash", False)
        and type(gate) is deepseek_v2.MoEGate
        and gate.weight.dtype != torch.float32
        and n_tokens > max(gate.rocm_router_max_tokens, gate.tiny_router_gemm_max_tokens, 0)
        and isinstance(topk, sglang_topk.TopK)
        and topk.topk_config.output_format == sglang_topk.TopKOutputFormat.STANDARD
        and _dispatches_forward_cuda(topk)
    )


def _dispatches_forward_cuda(topk) -> bool:
    """Whether ``topk(...)`` runs TopK.forward_cuda as installed (with its route): no forced fused-op backend,
    no torch.compile mode, and the method BaseFusedOp resolved (resolved here as forward resolves it on its first
    call) is forward_cuda's."""
    from sglang.kernels.fused_op import get_fused_op_backend

    if get_fused_op_backend() is not None or getattr(topk, "is_torch_compile", False):
        return False
    method = topk._forward_method
    if method is None:
        method = topk._forward_method = topk._resolve_forward_method()
    return getattr(method, "__func__", None) is type(topk).forward_cuda


@sglang_route("sglang.srt.layers.moe.topk.TopK.forward_cuda", versions=_VERSIONS)
def _forward_cuda(
    self,
    hidden_states,
    router_logits,
    *,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
    dynamic_expert_bias=None,
    router_logits_partials=None,
):
    """The routing forward_gate's route staged for these logits, as forward_cuda returns select_experts' (the
    routed columns handed to sglang's capturer and recorder, then the TopK's waterfill step); any other call is
    sglang's."""
    routing = _take_staged(self, router_logits)
    if routing is None:
        return FallbackReason.OUT_OF_CONTRACT
    if (
        num_token_non_padded is not None
        or expert_location_dispatch_info is not None
        or dynamic_expert_bias is not None
        or router_logits_partials is not None
    ):
        raise RuntimeError(
            "the routing staged for these router logits was computed without the arguments this TopK call "
            "passes, and the logits are a stand-in sglang cannot route"
        )
    from sglang.srt.layers.moe import topk as sglang_topk

    topk_weights, topk_ids = routing
    config = self.topk_config
    config.torch_native = False
    routed_ids = topk_ids[:, : -config.num_shared_topk_slots]
    sglang_topk.capture_routed_experts_if_allowed(config, self.layer_id, routed_ids)
    sglang_topk.get_global_expert_distribution_recorder().on_select_experts(topk_ids=routed_ids)
    output = sglang_topk.StandardTopKOutput(topk_weights, topk_ids, router_logits)
    return self._apply_waterfill(output, hidden_states.shape[0])


# the routing forward_gate's route computed for the TopK call that follows it on its thread: (the TopK, the
# stand-in logits, the stream, (weights, ids)). The logits are held so that no other tensor takes their address.
_STAGED = threading.local()


def _stage(topk, logits, routing) -> None:
    _STAGED.routing = (topk, logits, _stream(logits), routing)


def _take_staged(topk, logits):
    """The staged routing when it is this TopK's for these logits on this stream, taken once; else None, the
    stage left for the call it was made for."""
    staged = getattr(_STAGED, "routing", None)
    if staged is None:
        return None
    staged_topk, staged_logits, stream, routing = staged
    if staged_topk is not topk or staged_logits is not logits or stream != _stream(logits):
        return None
    _STAGED.routing = None
    return routing


def clear_staged() -> None:
    """Drop a staged routing."""
    _STAGED.routing = None


def _stream(tensor):
    import torch

    return torch.cuda.current_stream(tensor.device).cuda_stream if tensor.is_cuda else None
