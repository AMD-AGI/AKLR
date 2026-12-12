# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for these projections: its Kimi-K3 bf16 GEMM (kimi_k3._k3_bf16_gemm, which the MoE front
calls with a float32 output and the merged KDA in-projection reaches through its linear method) on the bf16
weight, here the fp8 weight dequantized once, outside any timed call."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = [
    "KimiK3Fp8LinearBaseline",
    "KimiK3Fp8MoeFrontBaseline",
    "KimiK3Mxfp8LinearBaseline",
    "KimiK3Mxfp8MoeFrontBaseline",
]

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


class KimiK3Fp8MoeFrontBaseline(OpBaseline):
    def baseline(
        self, *, x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, out=None
    ):
        """sglang's KimiK3MoE._fused_front GEMM: _k3_bf16_gemm on its merged bf16 [gate_up | router | latent] weight,
        float32 out (here the fp8 blocks dequantized, the weight made once)."""
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        key = ("front", gate_up_weight.data_ptr(), router_weight.data_ptr(), latent_weight.data_ptr())
        if key not in _DEQUANTIZED:
            _DEQUANTIZED[key] = torch.cat(
                [
                    _dequantized(gate_up_weight, gate_up_scale),
                    router_weight.bfloat16(),
                    _dequantized(latent_weight, latent_scale),
                ]
            )
        return {"out": _k3_bf16_gemm(x, _DEQUANTIZED[key], out=out, out_dtype=torch.float32)}


class KimiK3Mxfp8LinearBaseline(OpBaseline):
    def baseline(self, *, x, weight, weight_scale, out_dtype, out=None):
        """What sglang 1.0.0 runs for the projection: its plain linear method (UnquantizedLinearMethod.apply, which
        takes AITER's tuned GEMM or hipBLASLt on ROCm) on the bf16 weight, here the MXFP8 weight dequantized once."""
        from types import SimpleNamespace

        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        from aklr.plugins.sglang.layers.k3_fp8_linear.reference import dequantize_mxfp8, mxfp8_rows

        key = ("mxfp8", weight.data_ptr(), weight_scale.data_ptr(), tuple(weight.shape), weight.device)
        if key not in _DEQUANTIZED:
            _DEQUANTIZED[key] = SimpleNamespace(
                weight=dequantize_mxfp8(*mxfp8_rows(weight, weight_scale)).bfloat16()
            )
        y = UnquantizedLinearMethod().apply(_DEQUANTIZED[key], x)
        if out is None:
            return {"out": y if y.dtype == out_dtype else y.to(out_dtype)}
        return {"out": out.copy_(y)}


class KimiK3Mxfp8MoeFrontBaseline(OpBaseline):
    def baseline(
        self, *, x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, out=None
    ):
        """sglang's KimiK3MoE._fused_front GEMM: _k3_bf16_gemm on its merged bf16 [gate_up | router | latent] weight,
        float32 out (here the MXFP8 blocks dequantized, the weight made once)."""
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        from aklr.plugins.sglang.layers.k3_fp8_linear.reference import dequantize_mxfp8, mxfp8_rows

        key = ("mxfp8 front", gate_up_weight.data_ptr(), router_weight.data_ptr(), latent_weight.data_ptr())
        if key not in _DEQUANTIZED:
            _DEQUANTIZED[key] = torch.cat(
                [
                    dequantize_mxfp8(*mxfp8_rows(gate_up_weight, gate_up_scale)).bfloat16(),
                    router_weight.bfloat16(),
                    dequantize_mxfp8(*mxfp8_rows(latent_weight, latent_scale)).bfloat16(),
                ]
            )
        return {"out": _k3_bf16_gemm(x, _DEQUANTIZED[key], out=out, out_dtype=torch.float32)}
