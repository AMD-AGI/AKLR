# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""m3_dspark_swiglu_mxfp8: the DSpark draft MLP's activation and its down projection's MXFP8 quant as one op.

The route takes ``MiniMaxM3DSparkMLP.forward`` where the draft's decoder layer calls it: vLLM's gate-up GEMM, the op
on its rows, and vLLM's down projection on the op's MXFP8 rows, which its MXFP8 kernel reads as they are. Where the
down projection's kernel cannot take MXFP8 rows, or the op declines, the MLP is vLLM's."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.m3_dspark_swiglu_mxfp8.contract import M3_DSPARK_SWIGLU_MXFP8

__all__ = ["m3_dspark_swiglu_mxfp8"]

_CALLER = "vllm.model_executor.models.qwen3_dflash.DFlashQwen3DecoderLayer.forward"
_MLP = "vllm.models.minimax_m3.common.dspark.MiniMaxM3DSparkMLP.forward"
_VERSIONS = ("0.35.0", "0.36.0")


@api(M3_DSPARK_SWIGLU_MXFP8)
def m3_dspark_swiglu_mxfp8(gate_up, limit=7.0, alpha=1.702, beta=1.0, x_q=None, x_scale=None): ...


def _takes_mxfp8(linear) -> bool:
    """Whether ``linear``'s kernel reads MXFP8 rows with row-major E8M0 scales as they are: vLLM's own test for the
    target model's projections."""
    from vllm.models.minimax_m3.amd.model import _can_fuse_input_norm_mxfp8

    return _can_fuse_input_norm_mxfp8(linear)


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed. No function of
# vLLM's names ``forward`` where the decoder layer calls the MLP (the call goes through ``Module.__call__``): the
# hook's check of the caller passes on ``forward(`` in ``DFlashQwen3DecoderLayer.forward``'s own definition.
@vllm_route(_CALLER, _MLP, versions=_VERSIONS)
def _mlp_forward(self, x):
    """vLLM's gate-up GEMM, m3_dspark_swiglu_mxfp8 on its rows, and vLLM's down projection on the op's MXFP8 rows;
    a down projection that cannot take them, or rows not in two dimensions, stay vLLM's."""
    if x.dim() != 2 or not _takes_mxfp8(self.down_proj):
        return FallbackReason.OUT_OF_CONTRACT
    act = self.act_fn
    gate_up, _ = self.gate_up_proj(x)
    rows, inter = gate_up.shape[0], gate_up.shape[1] // 2
    x_q = gate_up.new_empty((rows, inter), dtype=torch.float8_e4m3fn)
    x_scale = gate_up.new_empty((rows, inter // 32), dtype=torch.uint8)
    served = m3_dspark_swiglu_mxfp8(
        gate_up=gate_up, limit=act.swiglu_limit, alpha=act.alpha, beta=act.beta, x_q=x_q, x_scale=x_scale
    )
    if isinstance(served, FallbackReason):
        out, _ = self.down_proj(act(gate_up))
        return out
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    out, _ = self.down_proj(QuantizedActivation(x_q, x_scale, gate_up.dtype, x_q.shape, kMxfp8Dynamic))
    return out
