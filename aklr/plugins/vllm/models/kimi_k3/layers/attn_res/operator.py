# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.attn_res.baseline import (
    KimiK3AttnResBaseline,
    KimiK3AttnResFp8Baseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.attn_res.initializer import KimiK3AttnResInitializer
from aklr.plugins.vllm.models.kimi_k3.layers.attn_res.reference import (
    KimiK3AttnResFp8Reference,
    KimiK3AttnResReference,
)
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
b = Axis(name="b", description="blocks the residual has room for")
one = Axis(name="one", description="1")


class KimiK3AttnRes(Operator):
    """Kimi-K3's attention residual."""

    name = "vllm.kimi_k3_attn_res@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "p = prefix, or prefix + delta rounded to bf16, which prefix then holds; with"
            " write_block, blocks[:, num_blocks] holds p too. A row r of blocks[:, :num_blocks] and p"
            " scores sum(r * norm_weight * qk_weight) * rsqrt(mean(r ** 2) + eps), and mix is the rows"
            " weighted by the softmax of their scores. out = mix * rsqrt(mean(mix ** 2) +"
            " output_norm_eps) * output_norm_weight, or mix without an output_norm_weight, in float32"
            " up to its rounding to bf16. The rows of blocks after these are uninitialized and not"
            " read. This is vLLM's attn_res (vllm/models/kimi_k3/amd/ops/attn_res.py)"
        ),
        inputs={
            "prefix": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the sum of this block's layer outputs",
                mutable=True,
            ),
            "blocks": Tensor(
                shape=(m, b, h),
                dtypes=(torch.bfloat16,),
                description="the sums of the blocks before",
                mutable=True,
            ),
            "norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="the score norm's weight"
            ),
            "qk_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="the score projection's one row"
            ),
            "num_blocks": Scalar(type=int, description="the blocks written so far"),
            "write_block": Scalar(type=bool, description="whether p is written as a block"),
            "eps": Scalar(type=float, description="the score norm's variance_epsilon"),
            "output_norm_eps": Scalar(
                type=float,
                description="that of the norm after the residual, 0.0 without an output_norm_weight",
            ),
            "delta": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the layer output prefix does not have yet",
                optional=True,
            ),
            "output_norm_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="the weight of the norm after the residual",
                optional=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, h), dtypes=(torch.bfloat16,), description="the mix, normed", mutable=True
            ),
        },
    )

    reference = KimiK3AttnResReference
    baseline = KimiK3AttnResBaseline
    initializer = KimiK3AttnResInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether blocks has room for the blocks read and written, and every tensor is contiguous."""
        return super().supports(call) and _has_room(call) and is_dense(call)


class KimiK3AttnResFp8(Operator):
    """Kimi-K3's attention residual in FP8, for the linear layer that takes it."""

    name = "vllm.kimi_k3_attn_res_fp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "p = prefix, or prefix + delta rounded to bf16, which prefix then holds; with"
            " write_block, blocks[:, num_blocks] holds p too. A row r of blocks[:, :num_blocks] and p"
            " scores sum(r * norm_weight * qk_weight) * rsqrt(mean(r ** 2) + eps), and mix is the rows"
            " weighted by the softmax of their scores. out = mix * rsqrt(mean(mix ** 2) +"
            " output_norm_eps) * output_norm_weight, or mix without an output_norm_weight, in float32"
            " up to its rounding to bf16. The rows of blocks after these are uninitialized and not"
            " read. That is then quantized a token at a time in float32: scale = max(max(abs(row)),"
            " 1e-10) * (1 / 448) and out = e4m3(clamp(row * (1 / scale), -448, 448)). This is vLLM's"
            " attn_res (vllm/models/kimi_k3/amd/ops/attn_res.py) with a quant_dtype of float8_e4m3fn"
        ),
        inputs={
            "prefix": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the sum of this block's layer outputs",
                mutable=True,
            ),
            "blocks": Tensor(
                shape=(m, b, h),
                dtypes=(torch.bfloat16,),
                description="the sums of the blocks before",
                mutable=True,
            ),
            "norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="the score norm's weight"
            ),
            "qk_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="the score projection's one row"
            ),
            "num_blocks": Scalar(type=int, description="the blocks written so far"),
            "write_block": Scalar(type=bool, description="whether p is written as a block"),
            "eps": Scalar(type=float, description="the score norm's variance_epsilon"),
            "output_norm_eps": Scalar(
                type=float,
                description="that of the norm after the residual, 0.0 without an output_norm_weight",
            ),
            "delta": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the layer output prefix does not have yet",
                optional=True,
            ),
            "output_norm_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="the weight of the norm after the residual",
                optional=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, h),
                dtypes=(torch.float8_e4m3fn,),
                description="the mix, normed, over its token's scale",
                mutable=True,
            ),
            "scale": Tensor(
                shape=(m, one), dtypes=(torch.float32,), description="each token's scale", mutable=True
            ),
        },
    )

    reference = KimiK3AttnResFp8Reference
    baseline = KimiK3AttnResFp8Baseline
    initializer = KimiK3AttnResInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = call["prefix"].shape
        return {
            "out": torch.empty(rows, dtype=torch.float8_e4m3fn, device="meta"),
            "scale": torch.empty((rows[0], 1), dtype=torch.float32, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether blocks has room for the blocks read and written, and every tensor is contiguous."""
        return super().supports(call) and _has_room(call) and is_dense(call)


def _has_room(call: dict[str, Any]) -> bool:
    return bool(0 <= call["num_blocks"] <= call["blocks"].shape[1] - call["write_block"])
