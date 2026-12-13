# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for these projections: its Kimi-K3 bf16 GEMM (kimi_k3._k3_bf16_gemm, which the MoE front
calls with a float32 output and the merged KDA in-projection reaches through its linear method) on the bf16
weight, here the fp8 weight dequantized once, outside any timed call: shuffled or row-major as the weight is marked."""

from collections import OrderedDict

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = [
    "KimiK3Fp8LinearBaseline",
    "KimiK3Fp8MoeFrontBaseline",
    "KimiK3Mxfp8LinearBaseline",
    "KimiK3Mxfp8MoeFrontBaseline",
]

# the bf16 weights of the last few fp8 / MXFP8 weights, each made once (sglang holds its bf16 weight from load) and
# kept with the tensors it was made of, so their storage is not reused while the entry lives
_CACHED = 8
_DEQUANTIZED: OrderedDict = OrderedDict()


def _made_once(sources, make):
    """``make()``'s bf16 weight of the tensors ``sources``, made at their first call."""
    key = tuple((t.data_ptr(), tuple(t.shape), t.dtype, getattr(t, "is_shuffled", False)) for t in sources)
    if key not in _DEQUANTIZED:
        _DEQUANTIZED[key] = (tuple(sources), make())
        while len(_DEQUANTIZED) > _CACHED:
            _DEQUANTIZED.popitem(last=False)
    _DEQUANTIZED.move_to_end(key)
    return _DEQUANTIZED[key][1]


def _dequantized(weight, weight_scale):
    """The bf16 weight of an fp8 weight and its scales: aiter's 16 x 16 shuffle ([N / 16][K / 32][2][16][16]) undone
    where the weight is marked shuffled (``is_shuffled``), row-major as it is otherwise."""

    def make():
        n, k = weight.shape
        codes = weight
        if getattr(weight, "is_shuffled", False):
            codes = weight.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)
        return (codes.float() * weight_scale.float()[:, None]).bfloat16()

    return _made_once((weight, weight_scale), make)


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

        weight = _made_once(
            (gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale),
            lambda: torch.cat(
                [
                    _dequantized(gate_up_weight, gate_up_scale),
                    router_weight.bfloat16(),
                    _dequantized(latent_weight, latent_scale),
                ]
            ),
        )
        return {"out": _k3_bf16_gemm(x, weight, out=out, out_dtype=torch.float32)}


class KimiK3Mxfp8LinearBaseline(OpBaseline):
    def baseline(self, *, x, weight, weight_scale, out_dtype, out=None):
        """What sglang 1.0.0 runs for the projection: its plain linear method (UnquantizedLinearMethod.apply, which
        takes AITER's tuned GEMM or hipBLASLt on ROCm) on the bf16 weight, here the MXFP8 weight dequantized once.

        One GEMM of the whole weight, as the op holds no split point. Past its merged token limit (256 rows) sglang
        runs Kimi-K3's merged in-projection as two GEMMs, one after the other: the [q, k, v, g] rows through this
        linear method, the [f_a | b] rows through kimi_k3_tiny_gemm. On MI355X at TP8's shapes those two take 5.5-6.6%
        less time than the one merged GEMM at 320, 352 and 384 rows, so the speedups recorded against it are about
        6% above the ones against sglang's own path there."""
        from types import SimpleNamespace

        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        from aklr.plugins.sglang.layers.k3_fp8_linear.reference import dequantize_mxfp8, mxfp8_rows

        layer = _made_once(
            (weight, weight_scale),
            lambda: SimpleNamespace(weight=dequantize_mxfp8(*mxfp8_rows(weight, weight_scale)).bfloat16()),
        )
        y = UnquantizedLinearMethod().apply(layer, x)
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

        weight = _made_once(
            (gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale),
            lambda: torch.cat(
                [
                    dequantize_mxfp8(*mxfp8_rows(gate_up_weight, gate_up_scale)).bfloat16(),
                    router_weight.bfloat16(),
                    dequantize_mxfp8(*mxfp8_rows(latent_weight, latent_scale)).bfloat16(),
                ]
            ),
        )
        return {"out": _k3_bf16_gemm(x, weight, out=out, out_dtype=torch.float32)}
