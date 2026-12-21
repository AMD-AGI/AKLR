# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs on gfx950 for ``MiniMaxM3MoE.forward`` with the shared expert fused in, before the runner's
all-reduce, each launch as vLLM makes it:

- the gate as ``GateLinear.forward`` runs it for a float32 weight and float32 logits on gfx950 (its ROCm bf16x3
  tier, ``rocm_bf16x3_router_gemm_dispatch``): the bf16x3 router GEMM on the weight's bf16 split from 2048 rows;
  below that aiter's ``gemm_a16w32`` where aiter is enabled and has it, else vLLM's fp32 router kernel up to 32 rows
  and ``F.linear`` in float32 between them;
- aiter's biased grouped top-k of one group, renormalized and scaled by routed_scaling_factor, into the first
  topk columns of vLLM's routing buffers, whose last column holds the shared expert at weight 1
  (``rocm_aiter_grouped_topk``, ``init_aiter_topK_meta_data``);
- aiter's fused MoE as ``rocm_aiter_fused_experts`` calls it for W4A4 MXFP4 experts: per_1x32, gpt-oss's SwiGLU
  with the gate and up rows apart, the swiglu limit, no padding.

The gate's bf16 split and the routing buffers are made once per weight and row count, as vLLM makes them after
loading and at start-up, not in a timed call.

aiter asks its providers at each call. A served process has AKLR among them (the vLLM plugin enables it under
AKLR_AITER_PLUGIN=1, as the recipes set it); ``setup`` enables it for this process the same way, so that AKLR's
dispatcher answers aiter's calls from its committed schemas as it does in a served step. A step this image cannot
run as vLLM does (no aiter, no vLLM's router GEMMs, not gfx950) raises ``NotImplementedError``."""

import os

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxM3Mxfp4MoeBaseline"]

_SOURCE = "minimax_m3_mxfp4_moe's baseline: AKLR as in a served process"
# the gate's bf16x3 split by the weight's address, split once after loading in vLLM; an entry keeps its weight, so
# that no other tensor gets the address while the split is kept
_SPLITS: dict = {}
# vLLM's routing buffers by (device, rows, topk, shared expert), the shared column filled once
_ROUTES: dict = {}


class MinimaxM3Mxfp4MoeBaseline(OpBaseline):
    enabled_here = False

    def setup(self) -> None:
        """AKLR among the providers aiter asks, as a served process has it; left as it is where it already is."""
        try:
            from aiter import plugin
        except ImportError:
            return  # an aiter without the plugin interface runs its own kernels, served or not
        from aklr.plugins.aiter.provider import NAME, enable

        if NAME not in plugin.status()["enabled"]:
            self.enabled_here = enable(_SOURCE)

    def teardown(self) -> None:
        if self.enabled_here:
            from aiter import plugin

            from aklr.plugins.aiter.provider import NAME

            others = [name for name in plugin.status()["enabled"] if name != NAME]
            plugin.configure(source=_SOURCE, enable=others)
            self.enabled_here = False

    def baseline(
        self,
        *,
        hidden_states,
        router_weight,
        correction_bias,
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk,
        routed_scaling_factor=2.0,
        swiglu_limit=7.0,
        out_dtype=None,
        out=None,
    ):
        """vLLM's out [n_tokens, model_dim], this rank's share."""
        try:
            from aiter import ActivationType, QuantType, biased_grouped_topk
            from aiter.fused_moe import fused_moe
            from aiter.ops.flydsl.moe_common import GateMode
        except ImportError as e:
            raise NotImplementedError("vLLM's MiniMax-M3 MoE runs on aiter") from e
        logits = _router_logits(hidden_states, router_weight)
        weights, ids = _routing_buffers(
            hidden_states.device, hidden_states.shape[0], topk, router_weight.shape[0]
        )
        biased_grouped_topk(
            logits,
            correction_bias,
            weights[:, :topk],
            ids[:, :topk],
            1,
            1,
            True,
            float(routed_scaling_factor),
        )
        result = fused_moe(
            hidden_states,
            w1,
            w2,
            weights,
            ids,
            None,
            ActivationType.Swiglu,
            QuantType.per_1x32,
            False,
            w1_scale,
            w2_scale,
            None,
            None,
            num_local_tokens=None,
            dtype=out_dtype or hidden_states.dtype,
            hidden_pad=0,
            intermediate_pad=0,
            bias1=None,
            bias2=None,
            # rocm_aiter_ops.get_moe_dispatch_policy(): vLLM's env, default 0
            moe_sorting_dispatch_policy=int(os.environ.get("VLLM_ROCM_AITER_MOE_DISPATCH_POLICY", "0")),
            swiglu_limit=float(swiglu_limit),
            gate_mode=GateMode.SEPARATED.value,
        )
        return {"out": result if out is None else out.copy_(result)}


def _router_logits(x, router_weight):
    """The gate's float32 logits [n, n_routed] as GateLinear's ROCm bf16x3 tier computes them on gfx950."""
    try:
        from vllm.model_executor.layers.fused_moe.router import bf16x3_router_gemm_rocm
        from vllm.model_executor.layers.fused_moe.router.gate_linear import (
            rocm_bf16x3_router_gemm_dispatch_impl,
        )
    except ImportError as e:
        raise NotImplementedError("vLLM's MiniMax-M3 gate needs vLLM's router GEMMs") from e
    if not bf16x3_router_gemm_rocm.platform_supported():
        raise NotImplementedError("vLLM's MiniMax-M3 gate is measured on gfx950")
    key = (router_weight.data_ptr(), tuple(router_weight.shape))
    if key not in _SPLITS:
        _SPLITS[key] = (router_weight, bf16x3_router_gemm_rocm.split_bf16x3(router_weight))
    return rocm_bf16x3_router_gemm_dispatch_impl(x, router_weight, _SPLITS[key][1])


def _routing_buffers(device, rows, topk, n_routed):
    """vLLM's top-k weights and ids [rows, topk + 1] (the rows of ``init_aiter_topK_meta_data``'s buffers a call
    uses), the last column the shared expert, expert n_routed, at weight 1."""
    key = (device, rows, topk, n_routed)
    if key not in _ROUTES:
        weights = torch.empty((rows, topk + 1), dtype=torch.float32, device=device)
        ids = torch.empty((rows, topk + 1), dtype=torch.int32, device=device)
        weights[:, topk:].fill_(1.0)
        ids[:, topk:].fill_(n_routed)
        _ROUTES[key] = (weights, ids)
    return _ROUTES[key]
