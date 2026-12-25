# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.moe.baseline import Qwen38MoEMxfp4Baseline
from aklr.plugins.sglang.models.qwen38_flash_next.moe.initializer import Qwen38MoEMxfp4Initializer
from aklr.plugins.sglang.models.qwen38_flash_next.moe.reference import Qwen38MoEMxfp4Reference

BF16 = (torch.bfloat16,)
U8 = (torch.uint8,)

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="hidden size")
n = Axis(name="n", description="routed experts")
s = Axis(name="s", description="shared experts: 1")
e = Axis(name="e", description="expert slots: the n routed experts, then the shared one")
g = Axis(name="g", description="rows of an expert's gate-up weight: its gate rows, then its up rows")
k_bytes = Axis(name="k_bytes", description="bytes of k MXFP4 values: two a byte")
i_bytes = Axis(name="i_bytes", description="bytes of the MXFP4 values of an expert's intermediate size")
k_groups = Axis(name="k_groups", description="32-groups of k")
i_groups = Axis(
    name="i_groups",
    description="32-groups of an expert's intermediate size, rounded up to 8 as e8m0_shuffle does",
)


class Qwen38MoEMxfp4(Operator):
    """The MoE of a Qwen3.8-Flash-Next decoder layer of Quark MXFP4 experts on one GPU: the whole forward of
    sglang's Qwen2MoeSparseMoeBlock, from the gate to the experts' weighted sum.
    """

    name = "sglang.qwen38_moe_mxfp4@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = the forward of sglang's Qwen2MoeSparseMoeBlock as a Qwen3.8-Flash-Next server builds"
            " the layer on gfx950 with Quark MXFP4 weights and activations, aiter's fused MoE and the"
            " shared expert merged into the routed ones, on one GPU: the gate's logits hidden_states @"
            " gate_weight.T are bf16; a token's top_k routed experts of the largest logits are weighed by"
            " the softmax of these top_k logits, and the shared expert, slot n, by the sigmoid of"
            " hidden_states @ shared_expert_gate_weight.T; an expert is down(silu(gate(x)) * up(x)) of its"
            " rows of w13_weight and w2_weight, each linear's input quantized to MXFP4 per 32 values as"
            " aiter's fused MoE does; the last intermediate_pad of its gate rows, of its up rows and of its"
            " down columns are padding, 0 as sglang's loader leaves them, which sglang has aiter leave out,"
            " so no part of the expert; output is the weighted sum. hidden_states is forward's argument,"
            " the rest what the layer holds: the weights of its gate and shared_expert_gate, the experts'"
            " weights and scales as sglang keeps them after loading (bytes of two MXFP4 values, aiter's"
            " shuffle_weight; e8m0 scales, aiter's e8m0_shuffle), the experts' intermediate_pad and TopK's"
            " top_k"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, k), dtypes=BF16, description="a row a token"),
            "gate_weight": Tensor(shape=(n, k), dtypes=BF16, description="gate.weight"),
            "shared_expert_gate_weight": Tensor(
                shape=(s, k), dtypes=BF16, description="shared_expert_gate.weight"
            ),
            "w13_weight": Tensor(
                shape=(e, g, k_bytes),
                dtypes=U8,
                description="experts.w13_weight, shuffled in tiles of 16 rows x 16 bytes and marked so",
            ),
            "w13_weight_scale": Tensor(
                shape=(e, g, k_groups),
                dtypes=U8,
                description="experts.w13_weight_scale: e8m0, one for 32 values of a row, shuffled",
            ),
            "w2_weight": Tensor(
                shape=(e, k, i_bytes),
                dtypes=U8,
                description="experts.w2_weight, shuffled in tiles of 16 rows x 16 bytes and marked so",
            ),
            "w2_weight_scale": Tensor(
                shape=(e, k, i_groups),
                dtypes=U8,
                description="experts.w2_weight_scale: e8m0, one for 32 values of a row, shuffled",
            ),
            "intermediate_pad": Scalar(
                type=int,
                description=(
                    "experts.intermediate_pad: the last of an expert's gate rows, up rows and down columns"
                    " that are padding: 128, or 0 with SGLANG_AITER_K3_OPT=1"
                ),
            ),
            "top_k": Scalar(type=int, description="topk.topk_config.top_k: routed experts a token"),
        },
        outputs={"output": Tensor(shape=(m, k), dtypes=BF16, description="the MoE's output", mutable=True)},
    )

    reference = Qwen38MoEMxfp4Reference
    baseline = Qwen38MoEMxfp4Baseline
    initializer = Qwen38MoEMxfp4Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the experts' weights are marked shuffled, the slots are the routed experts and
        one shared, the sizes are those of the bytes, of the 32-groups and of gate and up, and the scales are
        whole tiles of e8m0_shuffle but for the padding its rounding adds to w2_weight_scale's columns.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        intermediate = sizes["g"] // 2  # padding included
        return (
            all(getattr(call[name], "is_shuffled", False) is True for name in ("w13_weight", "w2_weight"))
            and sizes["s"] == 1
            and sizes["e"] == sizes["n"] + 1
            and 0 < call["top_k"] <= sizes["n"]
            and sizes["k"] == 2 * sizes["k_bytes"] == 32 * sizes["k_groups"]
            and intermediate == 2 * sizes["i_bytes"]
            and sizes["i_groups"] == -(-intermediate // 256) * 8
            and all(sizes[name] % 256 == 0 for name in ("k", "g"))
            and 0 <= call["intermediate_pad"] < intermediate
            and call["intermediate_pad"] % 32 == 0
        )
