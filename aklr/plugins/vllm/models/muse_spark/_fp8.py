# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's FP8 dense linears on vLLM 0.36.0.

vLLM 0.36.0 can quantize the target model's fused QKV + o-gate projection (``qkv_proj``), the MoE's pooler and its
unpooler online to FP8 (``--quantization-config`` with ``fp8_per_channel``; vLLM's ``models/muse_spark/amd/
fp8_dense.py``): their ``quant_method`` is ``Fp8PtpcOnlineLinearMethod`` and their weight FP8 with a scale a row. Where
the layer's kernel takes FP8 rows, vLLM's decoder layer has the norm before it quantize them (``forward_fp8``, and
``after_attention`` handing the pooler ``fp8_act``). AKLR's Muse Spark routes read those weights as the bf16 matrix
the rows are multiplied by, and mirror vLLM's bf16 path: a layer with any of them in FP8 is vLLM's."""

from __future__ import annotations

__all__ = ["fp8_dense"]

# vLLM's online FP8 method, the one Muse Spark accepts on these layers (fp8_dense.use_online_fp8)
_FP8_METHOD = "Fp8PtpcOnlineLinearMethod"


def fp8_dense(*layers) -> bool:
    """Whether vLLM quantized any of ``layers`` (a linear layer, or None) to FP8 (its ``fp8_dense.is_fp8``)."""
    return any(
        any(cls.__name__ == _FP8_METHOD for cls in type(getattr(layer, "quant_method", None)).__mro__)
        for layer in layers
        if layer is not None
    )
