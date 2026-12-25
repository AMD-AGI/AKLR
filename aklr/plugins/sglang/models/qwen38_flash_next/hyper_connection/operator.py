# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.hyper_connection.baseline import (
    Qwen38HyperConnectionBaseline,
)
from aklr.plugins.sglang.models.qwen38_flash_next.hyper_connection.initializer import (
    Qwen38HyperConnectionInitializer,
)
from aklr.plugins.sglang.models.qwen38_flash_next.hyper_connection.reference import (
    Qwen38HyperConnectionReference,
)

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="hidden size")
h = Axis(name="h", description="residual streams (hc_count)")
s = Axis(name="s", description="the streams of a token side by side: h * k")
r = Axis(name="r", description="width between the mix's two projections (hc_lowrank)")


class Qwen38HyperConnection(Operator):
    """The junction of two blocks of Qwen3.8-Flash-Next: a block's output written back into the residual
    streams, the streams normalized, and mixed into the next block's input.

    In sglang it is two calls, combine_and_normalize of the block's GatedResidual and then mix of the next
    block's. A write-back's gates are a projection of the normalized streams its block's input was mixed of.
    sglang keeps these streams for it. Here the projection is taken with the mix, so what is kept is its 4
    logits a token.
    """

    name = "sglang.qwen38_hyper_connection@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "new_residual = residual + block_output * (2 * sigmoid(inject_logits)), a gate for each stream,"
            " in bf16; normed = each stream of new_residual * rsqrt(mean(its squares) + eps) * (1 +"
            " norm_weight); mixed_input = the mean over the streams of sigmoid(silu((normed @"
            " down_weight.T) / h) @ up_weight.T) * normed; next_inject_logits = (normed @ inject_weight.T)"
            " / h, which the write-back of the next block's output takes as inject_logits. sglang computes"
            " it in GatedResidual.combine_and_normalize of the block, whose arguments block_output and"
            " residual are, and in GatedResidual.mix of the next block, whose weights the others are"
        ),
        inputs={
            "block_output": Tensor(shape=(m, k), dtypes=BF16, description="the block's output"),
            "residual": Tensor(
                shape=(m, s), dtypes=BF16, description="the streams the block's input was mixed of"
            ),
            "inject_logits": Tensor(
                shape=(m, h),
                dtypes=F32,
                description="the logits of the write-back's gates, next_inject_logits of the junction before",
            ),
            "norm_weight": Tensor(shape=(s,), dtypes=BF16, description="hc_norm.weight, of the next block"),
            "eps": Scalar(type=float, description="hc_norm.variance_epsilon"),
            "down_weight": Tensor(
                shape=(r, s), dtypes=BF16, description="input_mix_weight_down.weight, of the next block"
            ),
            "up_weight": Tensor(
                shape=(s, r), dtypes=BF16, description="input_mix_weight_up.weight, of the next block"
            ),
            "inject_weight": Tensor(
                shape=(h, s), dtypes=BF16, description="block_inject_weight.weight, of the next block"
            ),
        },
        outputs={
            "mixed_input": Tensor(
                shape=(m, k), dtypes=BF16, description="the next block's input", mutable=True
            ),
            "new_residual": Tensor(
                shape=(m, s), dtypes=BF16, description="the streams with the block's output", mutable=True
            ),
            "next_inject_logits": Tensor(
                shape=(m, h), dtypes=F32, description="the next block's inject_logits", mutable=True
            ),
        },
    )
    reference = Qwen38HyperConnectionReference
    baseline = Qwen38HyperConnectionBaseline
    initializer = Qwen38HyperConnectionInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and a row of the streams is the h streams of k side by side."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return sizes["s"] == sizes["h"] * sizes["k"]
