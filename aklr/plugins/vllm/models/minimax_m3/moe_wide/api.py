# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block past vLLM's decode glue as one op (``minimax_m3_moe_wide``), its route on
``MiniMaxM3MoE.forward`` (vLLM 0.35's ``models/minimax_m3/amd/model.py``).

Where it runs: a MoE layer's half takes vLLM's decode glue (``M3Glue.moe_half``, the decode MoE half's route) at a
pure decode step of up to 256 rows; any other step, c48's decode of 384 rows among them, comes to the module's own
forward, which this route replaces where the op serves: the router, the shared expert, the top-k, the routed experts,
the routed scale and the add in the op, then vLLM's all-reduce on the op's rows as its MoE runner reduces them. Where
the op does not serve the call (no schema at the width) or does not take the layer (``_layer``'s declines), the
route returns before anything launches and vLLM's forward runs as it is.

The route replaces a vLLM module's forward whose calls are vLLM's own (its router GEMM, ``MoERunner``), not one that
only calls aiter: the op takes vLLM's router, top-k selection, routed scale and add into its launches with aiter's
MoE. Cost of the placement: the route reads the layer's parameters as vLLM 0.35 holds them (the router, its bias, the
shared expert's preshuffled MXFP8 linears, the routed experts through the glue's ``AiterMoe.from_moe_module``) and
repeats its all-reduce condition; a vLLM release that changes ``MiniMaxM3MoE`` or ``MoERunner.forward`` needs this
route changed with it (it is declared for 0.35.0 alone)."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.moe_wide.contract import MINIMAX_M3_MOE_WIDE

# and the route (``hook.routes()`` registers it on import)
__all__ = ["MAX_ROWS", "MIN_ROWS", "minimax_m3_moe_wide", "moe_wide_partial"]

_LOGGER = logging.getLogger(__name__)
# the contract's rows: past the decode glue's 256 (vLLM's AITER_MAX_ROWS), to its SP prefill's 1024
MIN_ROWS, MAX_ROWS = 257, 1024
_SWIGLU = (1.702, 1.0, 7.0)  # MiniMax-M3's SwiGLU (alpha, beta, limit), the routed and the shared experts'
_ROUTED_SCALE = 2.0
_MODEL = "vllm.models.minimax_m3.amd.model"


@api(MINIMAX_M3_MOE_WIDE)
def minimax_m3_moe_wide(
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
): ...


def _scales(scale: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A block scale as [experts, rows, blocks], the contract's (the stock path may hold it flattened)."""
    return scale if scale.dim() == 3 else scale.view(weight.shape[0], weight.shape[1], -1)


def _mxfp8_kernel(linear):
    """The MXFP8 linear kernel vLLM runs ``linear`` with (ModelOpt keeps it on the method, Quark on the scheme)."""
    kernel = getattr(getattr(linear, "scheme", None), "ocp_mx_linear", None)
    return kernel if kernel is not None else getattr(getattr(linear, "quant_method", None), "kernel", None)


def _shared_declined(mlp) -> str | None:
    """Why the op does not take this shared expert: none (fused into the routed experts), its SwiGLU not the
    routed experts', or a linear not on aiter's preshuffled MXFP8 GEMM (whose codes and row-major E8M0 scales the
    contract's layout names)."""
    if mlp is None:
        return "shared expert fused into the routed experts' call"
    from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterFlyDSLMxfp8LinearKernel
    from vllm.models.minimax_m3.amd.glue.shared import swiglu_params

    if swiglu_params(mlp) != _SWIGLU:
        return f"shared SwiGLU (alpha, beta, limit) {swiglu_params(mlp)}"
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        if not isinstance(_mxfp8_kernel(linear), AiterFlyDSLMxfp8LinearKernel):
            return f"{linear.prefix}: not aiter's preshuffled MXFP8 GEMM"
    return None


def _runner_declined(moe) -> str | None:
    """Why the op does not take what this layer's MoE runner does around its experts: anything but plain tensor
    parallelism (expert, data, sequence or context parallelism, EPLB), routed-expert capture, or a router other than
    the sigmoid top-k with the correction bias and renormalized weights."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter

    runner = moe.experts
    config = runner.moe_config
    if config.use_ep or config.dp_size > 1 or config.is_sequence_parallel or config.pcp_size > 1:
        return "expert, data, sequence or context parallelism"
    if config.skip_final_all_reduce:
        return "the all-reduce deferred past the runner"
    router = runner.router
    if type(router) is not FusedTopKBiasRouter or router.eplb_state is not None:
        return f"router {type(router).__name__}"
    if router.capture_fn is not None:
        return "routed-expert capture"
    if router.scoring_func != "sigmoid" or not router.renormalize or router.num_fused_shared_experts:
        return "not the renormalized sigmoid top-k"
    if getattr(runner, "routed_input_transform", None) or getattr(runner, "routed_output_transform", None):
        return "routed input or output transform"
    return None


def _experts_declined(aiter_moe) -> str | None:
    """Why the op does not take the routed experts vLLM's aiter call takes (as ``AiterMoe`` mirrors it)."""
    from aiter import ActivationType

    if aiter_moe.activation != ActivationType.Swiglu or aiter_moe.hidden_pad or aiter_moe.intermediate_pad:
        return "not aiter's unpadded clamped SwiGLU"
    if aiter_moe.swiglu_limit != _SWIGLU[2]:
        return f"swiglu_limit {aiter_moe.swiglu_limit}"
    if not (getattr(aiter_moe.w1, "is_shuffled", False) and getattr(aiter_moe.w2, "is_shuffled", False)):
        return "weights not preshuffled"
    return None


def _layer(moe):
    """The op's layer operands of ``moe`` (a ``MiniMaxM3MoE``), or why it declines the layer; decided once a
    layer (host only: vLLM's parameters do not move after load)."""
    from vllm.models.minimax_m3.amd.glue.aiter_moe import AiterMoe

    mlp = moe.shared_experts
    why = _shared_declined(mlp) or _runner_declined(moe)
    if why is None and moe.routed_scaling_factor != _ROUTED_SCALE:
        why = f"routed_scaling_factor {moe.routed_scaling_factor}"
    if why is None and (
        moe.gate.weight.dtype != torch.float32 or moe.e_score_correction_bias.dtype != torch.float32
    ):
        why = "router not float32"
    if why is None:
        try:
            aiter_moe = AiterMoe.from_moe_module(moe)
        except ValueError as e:  # not aiter's MXFP4 experts, or what it does not mirror
            why = str(e)
    if why is None:
        why = _experts_declined(aiter_moe)
    if why is None and mlp.down_proj.weight.shape[1] != aiter_moe.inter_dim:
        why = "shared intermediate size not the routed experts'"
    if why is not None:
        return why
    e4m3, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    up, down = mlp.gate_up_proj, mlp.down_proj
    return (
        moe.gate.weight,
        moe.e_score_correction_bias,
        aiter_moe.w1,
        aiter_moe.w2,
        _scales(aiter_moe.w1_scale, aiter_moe.w1),
        _scales(aiter_moe.w2_scale, aiter_moe.w2),
        up.weight.view(e4m3),
        up.weight_scale.view(e8m0),
        down.weight.view(e4m3),
        down.weight_scale.view(e8m0),
    ), aiter_moe.topk


def _operands(moe):
    """``_layer``'s answer for ``moe``, cached on it."""
    cached = getattr(moe, "_aklr_moe_wide", None)
    if cached is None:
        cached = moe._aklr_moe_wide = _layer(moe)
    return cached


def moe_wide_partial(moe, hidden_states, shared_prequant=None):
    """This rank's partial of ``moe``'s MoE block (a ``MiniMaxM3MoE``): the op's ``out`` [num_tokens, hidden] bf16 as
    it comes, the shared expert's rows plus the routed experts' (the routed scale in them), before any all-reduce;
    or, before anything launches, the FallbackReason the op does not take the call with (rows outside the contract,
    no MXFP8 copy, a layer ``_layer`` declines, the op not serving the width or refusing at the call).

    ``hidden_states`` [num_tokens, hidden] bf16 are the post-attention norm's rows; ``shared_prequant`` their MXFP8
    copy as the norm hands vLLM's shared expert (``.data`` e4m3 codes, ``.scale`` row-major E8M0): the op's shared
    expert reads it, so without it the op does not run."""
    num_tokens, hidden_dim = hidden_states.shape
    if not MIN_ROWS <= num_tokens <= MAX_ROWS:
        return FallbackReason.OUT_OF_CONTRACT
    # the norm wrote no MXFP8 copy of the rows where a fused all-reduce + norm took them
    if shared_prequant is None:
        _LOGGER.debug("minimax_m3_moe_wide declines: no MXFP8 copy of the rows")
        return FallbackReason.OUT_OF_CONTRACT
    layer = _operands(moe)
    if isinstance(layer, str):
        _LOGGER.debug("minimax_m3_moe_wide declines: %s", layer)
        return FallbackReason.OUT_OF_CONTRACT
    weights, topk = layer
    qa = shared_prequant
    args = (
        hidden_states,
        qa.data.view(-1, hidden_dim),
        qa.scale.view(torch.float8_e8m0fnu),
        *weights,
        _ROUTED_SCALE,
        _SWIGLU[2],
    )
    serving = minimax_m3_moe_wide.serving(*args, topk=topk)
    if isinstance(serving, FallbackReason):
        return serving
    return minimax_m3_moe_wide(*args, topk=topk)


@vllm_route(f"{_MODEL}.MiniMaxM3DecoderLayer.forward", f"{_MODEL}.MiniMaxM3MoE.forward", versions=("0.35.0",))
def _moe_forward(self, hidden_states, shared_prequant=None):
    """``MiniMaxM3MoE.forward`` as the op where it serves the call (``moe_wide_partial``), then vLLM's all-reduce on
    its rows as the MoE runner reduces them (tensor parallelism alone: the declines leave no other reduction); else,
    before anything launches, vLLM's own forward."""
    out = moe_wide_partial(self, hidden_states, shared_prequant)
    if isinstance(out, FallbackReason):
        return out
    if self.tp_size > 1:
        from vllm.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    return out.view(hidden_states.shape)
