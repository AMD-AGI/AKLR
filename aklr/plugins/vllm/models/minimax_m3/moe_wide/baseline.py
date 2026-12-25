# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35 runs for MiniMax-M3's MoE block past its decode glue's rows (``MiniMaxM3MoE.forward``), on the
op's inputs and in vLLM's order, the all-reduce after it left out:

1. the router, ``GateLinear``'s ROCm dispatch (``rocm_bf16x3_router_gemm_dispatch_impl``): below bf16x3's 2048 rows
   and without aiter's ``gemm_a16w32`` (the daily image's aiter), the rows copied to float32 and a float32 GEMM;
2. the shared expert on the norm's MXFP8 copy of the rows (``MiniMaxM3MLP.forward`` with its ``shared_prequant``,
   on the main stream past vLLM's 256 rows for the side stream): aiter's preshuffled MXFP8 GEMM as vLLM's
   ``AiterFlyDSLMxfp8LinearKernel`` calls it, vLLM's SwiGLU with its MXFP8 quant, the down GEMM alike;
3. the top-k, ``FusedTopKBiasRouter``'s: aiter's biased grouped top-k, the experts in vLLM's groups of 32 and every
   group kept (plain top-k), renormalized, the routed scale left for the output;
4. the routed experts, ``rocm_aiter_fused_experts``'s call of aiter's ``fused_moe`` (MXFP4 experts, ``per_1x32``,
   the clamped SwiGLU on separate gate and up rows): its sorts, the rows quantized to MXFP4, the two stages;
5. the runner's routed scale on the routed rows (bf16, in place) and ``shared + routed``.

vLLM's private functions are called where they are the stock call's own (the custom ops' bodies, the expert
grouping), so that the baseline is the served code and not a copy of it."""

import importlib

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxM3MoeWideBaseline"]

_ALPHA, _BETA = 1.702, 1.0  # MiniMax-M3's SwiGLU, its shared expert's as its routed experts'
_SWIGLU_BLOCK_M = (
    16  # MiniMaxM3MLP's rows a program of the SwiGLU with its MXFP8 quant (_SWIGLU_QUANT_BLOCK_M)
)
# GateLinear's bf16x3 split of the router (process_weights_after_loading's: made once, at load), by the weight
_SPLITS: dict[tuple, torch.Tensor] = {}


def _vllm(module: str, what: str):
    """``what`` of vLLM 0.35's ``module``: without it the baseline is unavailable, said, never replaced."""
    try:
        return getattr(importlib.import_module(module), what)
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            f"MiniMax-M3's wide MoE block's baseline is vLLM 0.35's own path ({module}.{what}): not here ({e})"
        ) from e


def _router(rows, weight):
    """GateLinear.forward's ROCm bf16x3 tier at these rows: its custom op's body on the weight and its split."""
    key = (weight.data_ptr(), tuple(weight.shape), weight._version)
    if key not in _SPLITS:
        _SPLITS[key] = _vllm(
            "vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_rocm", "split_bf16x3"
        )(weight)
    dispatch = _vllm(
        "vllm.model_executor.layers.fused_moe.router.gate_linear", "rocm_bf16x3_router_gemm_dispatch_impl"
    )
    return dispatch(rows, weight, _SPLITS[key])


def _mxfp8_gemm(x_q, x_scale, weight, weight_scale):
    """AiterFlyDSLMxfp8LinearKernel.apply_weights's GEMM: aiter's on the (16, 16)-preshuffled codes, row-major E8M0."""
    gemm = _vllm("vllm._aiter_ops", "_rocm_aiter_gemm_a8w8_blockscale_bpreshuffle_impl")
    e8m0 = torch.float8_e8m0fnu
    return gemm(x_q, weight, x_scale.view(e8m0), weight_scale.view(e8m0), torch.bfloat16)


def _shared(x_q, x_scale, w1, w1_scale, w2, w2_scale, limit):
    """MiniMaxM3MLP.forward on its prequantized rows: gate-up, the SwiGLU with its MXFP8 quant, down."""
    swiglu = _vllm("vllm.models.minimax_m3.amd.ops", "swiglu_oai_quantize_mxfp8")
    gate_up = _mxfp8_gemm(x_q, x_scale, w1, w1_scale)
    act_q, act_scale = swiglu(gate_up, alpha=_ALPHA, beta=_BETA, limit=limit, block_m=_SWIGLU_BLOCK_M)
    return _mxfp8_gemm(act_q, act_scale, w2, w2_scale)


def _topk(logits, bias, topk):
    """FusedTopKBiasRouter's top-k with aiter's fused MoE: aiter's biased grouped top-k in vLLM's groups."""
    from aiter import biased_grouped_topk

    groups = _vllm(
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router", "_aiter_get_num_expert_group"
    )(logits.shape[-1])
    weights = torch.empty((logits.shape[0], topk), dtype=torch.float32, device=logits.device)
    ids = torch.empty((logits.shape[0], topk), dtype=torch.int32, device=logits.device)
    biased_grouped_topk(logits, bias.to(logits.dtype), weights, ids, groups, groups, True, 1.0)
    return weights, ids


def _routed(rows, w1, w2, weights, ids, w1_scale, w2_scale, limit):
    """rocm_aiter_fused_experts's call for MXFP4 experts (AiterMxfp4Experts, no pads, the separate-gate SwiGLU): the
    custom op's body, aiter's fused_moe."""
    from aiter import ActivationType

    rocm_aiter_ops = _vllm("vllm._aiter_ops", "rocm_aiter_ops")
    quant = _vllm("vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe", "AiterQuantType").BLOCK_1X32
    return _vllm("vllm._aiter_ops", "_rocm_aiter_fused_moe_impl")(
        rows,
        w1,
        w2,
        weights,
        ids,
        activation_method=int(ActivationType.Swiglu),
        quant_method=quant.value,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        output_dtype=rows.dtype,
        gate_mode="separated",
        moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
        swiglu_limit=limit,
    )


class MinimaxM3MoeWideBaseline(OpBaseline):
    # the framework's own path, not a stand-in: a candidate is checked against it too (the harness's forge driver)
    framework_call = True

    def baseline(
        self,
        *,
        hidden_states,
        x_q,
        x_scale,
        router_weight,
        correction_bias,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        routed_scaling_factor,
        swiglu_limit,
        topk=4,
        out=None,
    ):
        """vLLM 0.35's MiniMaxM3MoE.forward past 256 rows, its all-reduce left out, in its order (the module
        docstring)."""
        limit = float(swiglu_limit)
        logits = _router(hidden_states, router_weight)
        shared = _shared(x_q, x_scale, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, limit)
        weights, ids = _topk(logits, correction_bias, topk)
        routed = _routed(hidden_states, w1, w2, weights, ids, w1_scale, w2_scale, limit)
        routed *= routed_scaling_factor  # the runner's RoutedScaleMode.OUTPUT
        result = shared + routed
        return {"out": result if out is None else out.copy_(result)}
