# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention residuals of Kimi-K3, AKLR's in the place of _apply_attn_res, which vLLM's decoder layers and
text model call.
"""

from functools import partial

import torch
from vllm import envs
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    FP8_DTYPE,
    QuantKey,
    kFp8DynamicTokenSym,
)
from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.kimi_k3.layers.attn_res.operator import KimiK3AttnRes, KimiK3AttnResFp8


class AklrAttnRes:
    """Called as vLLM's _apply_attn_res."""

    def __init__(self) -> None:
        self._bf16 = dispatcher(KimiK3AttnRes, fallback=_vllm_attn_res)
        self._fp8 = dispatcher(KimiK3AttnResFp8, fallback=partial(_vllm_attn_res, quant_dtype=FP8_DTYPE))
        if torch.float8_e4m3fn != FP8_DTYPE:  # the operator has no other FP8
            self._fp8 = partial(_vllm_attn_res, quant_dtype=FP8_DTYPE)

    def __call__(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        proj: ReplicatedLinear,
        norm: RMSNorm,
        num_valid_blocks: int,
        *,
        delta: torch.Tensor | None = None,
        output_norm: RMSNorm | None = None,
        write_block: bool = False,
        quant_key: QuantKey | None = None,
    ) -> torch.Tensor | QuantizedActivation:
        call = (
            prefix_sum,
            block_residual,
            norm.weight,
            proj.weight.squeeze(0),
            num_valid_blocks,
            write_block,
            norm.variance_epsilon,
            0.0 if output_norm is None else output_norm.variance_epsilon,
            delta,
            None if output_norm is None else output_norm.weight,
        )
        if envs.VLLM_BATCH_INVARIANT:  # a kernel goes by the step's rows, and vLLM's gives bf16 then
            return _vllm_attn_res(*call)  # type: ignore[return-value]  # one tensor without quant_dtype
        if quant_key != kFp8DynamicTokenSym:
            return self._bf16(*call)
        data, scale = self._fp8(*call)
        return QuantizedActivation(data, scale, prefix_sum.dtype, prefix_sum.shape, kFp8DynamicTokenSym)


def _vllm_attn_res(
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    num_blocks: int,
    write_block: bool,
    eps: float,
    output_norm_eps: float,
    delta: torch.Tensor | None = None,
    output_norm_weight: torch.Tensor | None = None,
    *,
    quant_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """vLLM's attn_res on the operators' inputs, by their names: compiled code leaves out the last that are
    None.
    """
    write_idx = num_blocks if write_block else -1
    return attn_res(  # type: ignore[no-any-return]  # vLLM's
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        write_idx,
        eps,
        output_norm_eps,
        quant_dtype=quant_dtype,
    )
