# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.dflash_conv.contract import (
    DFLASH_CONV_FINISH,
    DFLASH_CONV_PREPARE,
)

__all__ = ["dflash_conv_prepare", "dflash_conv_finish_add_rmsnorm"]


@api(DFLASH_CONV_PREPARE)
def dflash_conv_prepare(coeff, x, base0, block_size=5, out=None, d1=None): ...


@api(DFLASH_CONV_FINISH)
def dflash_conv_finish_add_rmsnorm(
    x, d1, base1, residual, weight, eps=1e-5, block_size=5, out=None, residual_out=None
): ...


def _k31_conv_shape(conv, hidden, block_size=5):
    return (
        conv.block_size == block_size
        and conv.taps == 2
        and conv.num_groups == 448
        and conv.group_size == 16
        and tuple(getattr(conv.base_kernel, "shape", ())) == (2, 2, 7168)
        and getattr(conv.base_kernel, "dtype", None) == hidden.dtype
        and getattr(conv.base_kernel, "is_cuda", False)
        and conv.base_kernel.is_contiguous()
    )


@sglang_route("sglang.srt.models.dflash.DFlashGroupedConv.prepare", versions=("1.0.0",))
def _prepare(self, hidden_states):
    import torch

    if (
        getattr(self, "fused", False) is not True
        or not isinstance(hidden_states, torch.Tensor)
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or not hidden_states.is_contiguous()
        or tuple(hidden_states.shape[1:]) != (7168,)
        or not _k31_conv_shape(self, hidden_states)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    weight = getattr(getattr(self, "kernel_projection", None), "weight", None)
    if not (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (1792, 7168)
        and weight.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    m = hidden_states.shape[0]
    out = torch.empty((m, 7168), dtype=torch.bfloat16, device=hidden_states.device)
    d1 = torch.empty((m, 2, 448), dtype=torch.bfloat16, device=hidden_states.device)
    base0 = self.base_kernel[0]
    # asked before the projection, which SGLang's own prepare would run again after a fallback
    reason = dflash_conv_prepare.fallback_reason(
        coeff=hidden_states.new_empty((m, 1792)), x=hidden_states, base0=base0, block_size=5, out=out, d1=d1
    )
    if reason is not None:
        return reason
    coeff = self.kernel_projection(hidden_states)[0]
    if tuple(coeff.shape) != (m, 1792) or coeff.dtype != torch.bfloat16 or not coeff.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    res = dflash_conv_prepare(coeff=coeff, x=hidden_states, base0=base0, block_size=5, out=out, d1=d1)
    if isinstance(res, FallbackReason):
        return res
    return out, d1


@sglang_route("sglang.srt.models.dflash.DFlashGroupedConv.finish_add_norm", versions=("1.0.0",))
def _finish_add_norm(self, hidden_states, coefficients, residual, norm):
    import torch

    if (
        getattr(self, "fused", False) is not True
        or not isinstance(hidden_states, torch.Tensor)
        or not isinstance(coefficients, torch.Tensor)
        or not isinstance(residual, torch.Tensor)
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or not hidden_states.is_contiguous()
        or tuple(hidden_states.shape[1:]) != (7168,)
        or not _k31_conv_shape(self, hidden_states)
        or not coefficients.is_cuda
        or coefficients.dtype != torch.bfloat16
        or tuple(coefficients.shape) != (hidden_states.shape[0], 2, 448)
        or not coefficients.is_contiguous()
        or not residual.is_cuda
        or residual.dtype != torch.bfloat16
        or residual.shape != hidden_states.shape
        or not residual.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    try:
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models.dflash import _is_plain_rmsnorm
    except ImportError:
        return FallbackReason.OUT_OF_CONTRACT
    if (
        not isinstance(norm, RMSNorm)
        or not _is_plain_rmsnorm(norm)
        or not isinstance(norm.weight, torch.Tensor)
        or not norm.weight.is_cuda
        or norm.weight.dtype != torch.bfloat16
        or tuple(norm.weight.shape) != (7168,)
        or not norm.weight.is_contiguous()
        or float(norm.variance_epsilon) != 1e-5
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = torch.empty_like(hidden_states)
    residual_out = torch.empty_like(residual)
    res = dflash_conv_finish_add_rmsnorm(
        x=hidden_states,
        d1=coefficients,
        base1=self.base_kernel[1],
        residual=residual,
        weight=norm.weight,
        eps=1e-5,
        block_size=5,
        out=out,
        residual_out=residual_out,
    )
    if isinstance(res, FallbackReason):
        return res
    return out, residual_out
