# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.block_fp8_linear.contract import BLOCK_FP8_LINEAR

__all__ = ["aiter_bpreshuffle_on", "block_fp8_linear", "e8m0_scale"]


@api(BLOCK_FP8_LINEAR)
def block_fp8_linear(x, w, w_scale, out=None): ...


def aiter_bpreshuffle_on() -> bool:
    """Whether sglang runs its block-fp8 linears on aiter's preshuffled GEMM: gfx950, SGLANG_USE_AITER=1 and
    ROCm 7.2 or later, decided at sglang's import."""
    from sglang.srt.layers.quantization import fp8_utils

    return bool(fp8_utils._use_aiter_bpreshuffle_gfx95)


def _falls_back(method, layer, x, bias) -> bool:
    """Whether Fp8LinearMethod.apply takes a path other than aiter_w8a8_block_fp8_linear's per-1 x 128 quant and
    preshuffled block-scale GEMM on a bf16 input: a bias, a quantized (tuple) or empty input, an MXFP8, Marlin
    or NPU method, an unshuffled weight, and the weights sglang gives another GEMM (a rowwise-fp8 copy, an e8m0
    scale copy, a bf16 copy)."""
    import torch
    from sglang.srt.layers.quantization import fp8_utils

    weight = layer.weight
    return (
        bias is not None
        or not isinstance(x, torch.Tensor)
        or x.dtype != torch.bfloat16
        or x.numel() == 0
        or not aiter_bpreshuffle_on()
        or method.use_marlin
        or not method.block_quant
        or method.use_mxfp8
        or getattr(method, "block_fp8_as_mxfp8", False)
        or method.weight_block_size != [128, 128]
        or method.w8a8_block_fp8_linear is not fp8_utils.aiter_w8a8_block_fp8_linear
        or not getattr(layer, "aiter_bpreshuffled", False)
        or getattr(layer, "_block_fp8_bf16_weight", None) is not None
        or getattr(weight, "_ptpc_weight", None) is not None
        or getattr(weight, "_mxscale_w_scale", None) is not None
    )


def e8m0_scale(layer):
    """The layer's block scale as e8m0 bytes, built once per scale tensor outside a graph capture, when every
    fp32 scale is a power of two (2**-127..2**127, the e8m0 range); None otherwise. A reload that rewrites the
    scale in place bumps its version, which rebuilds the copy."""
    import torch

    scale = layer.weight_scale_inv
    key = (scale.data_ptr(), scale._version)
    cached = getattr(layer, "_aklr_e8m0_scale", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    if torch.cuda.is_current_stream_capturing() or scale.dtype != torch.float32:
        return None
    mantissa, exponent = torch.frexp(scale)
    # 2**e for e in [-127, 127] is frexp's (0.5, e + 1)
    exact = bool(((mantissa == 0.5) & (exponent >= -126) & (exponent <= 128)).all())
    copy = (exponent + 126).to(torch.uint8).view(torch.float8_e8m0fnu) if exact else None
    layer._aklr_e8m0_scale = (key, copy)
    return copy


@sglang_route("sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply", versions=("1.0.0",))
def _fp8_linear_method_apply(self, layer, x, bias=None):
    """Fp8LinearMethod.apply on gfx950's aiter route for a bf16 input and a preshuffled 128 x 128 block-fp8
    weight: the op in place of aiter_w8a8_block_fp8_linear's quantization and GEMM, on the layer's e8m0 scale
    copy where the op serves that call, else on its fp32 scale. Every other call, and a shape the op does not
    serve, stays on sglang."""
    if _falls_back(self, layer, x, bias):
        return FallbackReason.OUT_OF_CONTRACT
    x_2d = x.view(-1, x.shape[-1])
    if x_2d.stride(-1) != 1:
        return FallbackReason.OUT_OF_CONTRACT
    w_scale = layer.weight_scale_inv
    e8m0 = e8m0_scale(layer)
    if e8m0 is not None and block_fp8_linear.fallback_reason(x=x_2d, w=layer.weight, w_scale=e8m0) is None:
        w_scale = e8m0
    out = block_fp8_linear(x_2d, layer.weight, w_scale)
    if isinstance(out, FallbackReason):
        return out
    return out.view(*x.shape[:-1], layer.weight.shape[0])
