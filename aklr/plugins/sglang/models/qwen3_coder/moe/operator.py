# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen3_coder.moe.baseline import Qwen3MoEFp8Baseline
from aklr.plugins.sglang.models.qwen3_coder.moe.initializer import Qwen3MoEFp8Initializer
from aklr.plugins.sglang.models.qwen3_coder.moe.reference import Qwen3MoEFp8Reference

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)
FP8 = (torch.float8_e4m3fn,)

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="hidden size")
n = Axis(name="n", description="experts")
g = Axis(
    name="g", description="rows of an expert's gate-up weight on this GPU: its gate rows, then its up rows"
)
i = Axis(name="i", description="an expert's intermediate size on this GPU")
g_blocks = Axis(name="g_blocks", description="128-blocks of g")
k_blocks = Axis(name="k_blocks", description="128-blocks of k")
i_blocks = Axis(name="i_blocks", description="128-blocks of i")


class Qwen3MoEFp8(Operator):
    """The MoE of a Qwen3-MoE decoder layer on one GPU of a tensor-parallel server: forward_normal of
    sglang's Qwen3MoeSparseMoeBlock, from the gate to the experts' weighted sum, which the layer sums over
    the GPUs.
    """

    name = "sglang.qwen3_moe_fp8@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = forward_normal of sglang's Qwen3MoeSparseMoeBlock as a Qwen3-MoE server builds it on"
            " AMD GPUs with fp8 weights on a GPU whose fp8 is e4m3fn and aiter's fused MoE, without expert"
            " parallel: the gate's logits hidden_states @ gate_weight.T are bf16; a token's top_k experts"
            " by its logits are weighed by their softmax over the experts divided by the top_k's sum; an"
            " expert is down(silu(gate(x)) * up(x)) of its rows of w13_weight and w2_weight, each linear's"
            " input quantized to fp8 per 128 columns as the checkpoint's activation scheme has it; output"
            " is the weighted sum on this GPU. hidden_states is forward_normal's argument, the rest what"
            " the layer holds: the gate's weight, the experts' weights as sglang keeps them after loading"
            " (e4m3fn, aiter's shuffle_weight, the checkpoint's scales), its top_k"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, k), dtypes=BF16, description="a row a token"),
            "gate_weight": Tensor(shape=(n, k), dtypes=BF16, description="gate.weight"),
            "w13_weight": Tensor(
                shape=(n, g, k),
                dtypes=FP8,
                description="experts.w13_weight, shuffled in 16 x 16 tiles and marked so",
            ),
            "w13_weight_scale_inv": Tensor(
                shape=(n, g_blocks, k_blocks),
                dtypes=F32,
                description="experts.w13_weight_scale_inv: a block's values over its codes",
            ),
            "w2_weight": Tensor(
                shape=(n, k, i),
                dtypes=FP8,
                description="experts.w2_weight, shuffled in 16 x 16 tiles and marked so",
            ),
            "w2_weight_scale_inv": Tensor(
                shape=(n, k_blocks, i_blocks),
                dtypes=F32,
                description="experts.w2_weight_scale_inv: a block's values over its codes",
            ),
            "top_k": Scalar(type=int, description="topk.topk_config.top_k: experts a token"),
        },
        outputs={
            "output": Tensor(
                shape=(m, k), dtypes=BF16, description="this GPU's share of the MoE's output", mutable=True
            ),
        },
    )

    reference = Qwen3MoEFp8Reference
    baseline = Qwen3MoEFp8Baseline
    initializer = Qwen3MoEFp8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the experts' weights are marked shuffled and the sizes are those of the
        128-blocks and of gate and up.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            getattr(call["w13_weight"], "is_shuffled", False) is True
            and getattr(call["w2_weight"], "is_shuffled", False) is True
            and sizes["g"] == 2 * sizes["i"]
            and all(sizes[f"{name}_blocks"] * 128 == sizes[name] for name in ("g", "k", "i"))
            and 0 < call["top_k"] <= sizes["n"]
        )
