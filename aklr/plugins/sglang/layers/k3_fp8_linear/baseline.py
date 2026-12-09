# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for these projections: its Kimi-K3 bf16 GEMM (kimi_k3._k3_bf16_gemm, which the MoE front
calls with a float32 output and the merged KDA in-projection reaches through its linear method) on the bf16
weight, here the fp8 weight dequantized once, outside any timed call."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3Fp8LinearBaseline"]

# the bf16 weight of each fp8 weight and scale, made once: sglang holds it from load
_DEQUANTIZED: dict = {}


def _dequantized(weight, weight_scale):
    """The bf16 weight of aiter's shuffled fp8 weight ([N / 16][K / 32][2][16][16] back to [N, K]) and its scales."""
    key = (weight.data_ptr(), weight_scale.data_ptr(), tuple(weight.shape), weight.device)
    if key not in _DEQUANTIZED:
        n, k = weight.shape
        codes = weight.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)
        _DEQUANTIZED[key] = (codes.float() * weight_scale.float()[:, None]).bfloat16()
    return _DEQUANTIZED[key]


class KimiK3Fp8LinearBaseline(OpBaseline):
    def baseline(self, *, x, weight, weight_scale, out_dtype, out=None):
        """sglang's _k3_bf16_gemm (srt/models/kimi_k3.py) on the bf16 weight. Its signature there:

        _k3_bf16_gemm(x, weight, out=None, out_dtype=None)
        """
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        return {"out": _k3_bf16_gemm(x, _dequantized(weight, weight_scale), out=out, out_dtype=out_dtype)}
