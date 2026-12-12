# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs for these projections on the bf16 weight, here the lower-precision weight dequantized once,
outside any timed call: its plain linear method (UnquantizedLinearMethod.apply, AITER's tuned GEMM on ROCm) for the KDA
in-projection, and its Kimi-K3 bf16 GEMM (kimi_k3._k3_bf16_gemm) for the MoE layer's merged front."""

from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = [
    "KimiK3Fp8LinearBaseline",
    "KimiK3Mxfp8LinearBaseline",
    "KimiK3Mxfp8MoeFrontBaseline",
]

# the bf16 weight of each lower-precision weight and scale, made once: sglang holds it from load
_DEQUANTIZED: dict = {}


def _dequantized(weight, weight_scale):
    """The bf16 weight of an fp8 weight and its scales: aiter's shuffled one ([N / 16][K / 32][2][16][16]) back in
    [N, K] order first, a row-major one as it is."""
    shuffled = getattr(weight, "is_shuffled", False)
    key = (weight.data_ptr(), weight_scale.data_ptr(), tuple(weight.shape), weight.device, shuffled)
    if key not in _DEQUANTIZED:
        n, k = weight.shape
        codes = (
            weight.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)
            if shuffled
            else weight
        )
        _DEQUANTIZED[key] = (codes.float() * weight_scale.float()[:, None]).bfloat16()
    return _DEQUANTIZED[key]


def _mx_dequantized(weight, weight_scale):
    """The bf16 weight of a tiled MXFP8 weight and its e8m0 scales."""
    from aklr.plugins.sglang.layers.k3_fp8_linear.reference import dequantize_mxfp8, mxfp8_rows

    key = ("mxfp8", weight.data_ptr(), weight_scale.data_ptr(), tuple(weight.shape), weight.device)
    if key not in _DEQUANTIZED:
        _DEQUANTIZED[key] = dequantize_mxfp8(*mxfp8_rows(weight, weight_scale)).bfloat16()
    return _DEQUANTIZED[key]


def _plain_linear(weight, x, out_dtype, out):
    """sglang's UnquantizedLinearMethod.apply of a layer holding ``weight``, in out_dtype (into ``out`` where given)."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    y = UnquantizedLinearMethod().apply(SimpleNamespace(weight=weight), x)
    if out is None:
        return {"out": y if y.dtype == out_dtype else y.to(out_dtype)}
    return {"out": out.copy_(y)}


class KimiK3Fp8LinearBaseline(OpBaseline):
    def baseline(self, *, x, weight, weight_scale, out_dtype, out=None):
        """sglang's UnquantizedLinearMethod.apply (srt/layers/quantization/unquant.py) on the bf16 weight. Its
        signature there:

        UnquantizedLinearMethod.apply(self, layer, x, bias=None)
        """
        return _plain_linear(_dequantized(weight, weight_scale), x, out_dtype, out)


class KimiK3Mxfp8LinearBaseline(OpBaseline):
    def baseline(self, *, x, weight, weight_scale, out_dtype, out=None):
        """sglang's UnquantizedLinearMethod.apply on the bf16 weight, as for kimi_k3_fp8_linear."""
        return _plain_linear(_mx_dequantized(weight, weight_scale), x, out_dtype, out)


class KimiK3Mxfp8MoeFrontBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x,
        gate_up_weight,
        gate_up_scale,
        router_weight,
        latent_weight,
        latent_scale,
        out_dtype,
        out=None,
    ):
        """KimiK3MoE._forward_fused's front GEMM: _k3_bf16_gemm on its merged bf16 [gate_up | router | latent] weight,
        out in out_dtype (bf16 on ROCm). Its signature there (srt/models/kimi_k3.py):

        _k3_bf16_gemm(x, weight, out=None, out_dtype=None)
        """
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        key = ("mxfp8 front", gate_up_weight.data_ptr(), router_weight.data_ptr(), latent_weight.data_ptr())
        if key not in _DEQUANTIZED:
            _DEQUANTIZED[key] = torch.cat(
                [
                    _mx_dequantized(gate_up_weight, gate_up_scale),
                    router_weight.bfloat16(),
                    _mx_dequantized(latent_weight, latent_scale),
                ]
            )
        return {"out": _k3_bf16_gemm(x, _DEQUANTIZED[key], out=out, out_dtype=out_dtype)}
