# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.minimax_m2.moe.baseline import (
    MiniMaxM2MoEFp8Baseline,
    MiniMaxM2MoEMxfp4Baseline,
)
from aklr.plugins.sglang.models.minimax_m2.moe.initializer import (
    MiniMaxM2MoEFp8Initializer,
    MiniMaxM2MoEMxfp4Initializer,
)
from aklr.plugins.sglang.models.minimax_m2.moe.reference import (
    MiniMaxM2MoEFp8Reference,
    MiniMaxM2MoEMxfp4Reference,
)

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)
FP8 = (torch.float8_e4m3fn,)
U8 = (torch.uint8,)

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="hidden size")
n = Axis(name="n", description="experts")
e = Axis(name="e", description="experts this GPU holds: all n without expert parallel")
g = Axis(
    name="g", description="rows of an expert's gate-up weight on this GPU: its gate rows, then its up rows"
)
i = Axis(name="i", description="an expert's intermediate size on this GPU")
g_blocks = Axis(name="g_blocks", description="128-blocks of g")
k_blocks = Axis(name="k_blocks", description="128-blocks of k")
i_blocks = Axis(name="i_blocks", description="128-blocks of i")
k_bytes = Axis(name="k_bytes", description="bytes of k MXFP4 values: two a byte")
i_bytes = Axis(name="i_bytes", description="bytes of the MXFP4 values of an expert's intermediate size")
k_groups = Axis(name="k_groups", description="32-groups of k")
i_groups = Axis(name="i_groups", description="32-groups of an expert's intermediate size")

# what forward_normal reads besides the experts' weights, the same in both formats
GATE_INPUTS: dict[str, Tensor | Scalar] = {
    "hidden_states": Tensor(shape=(m, k), dtypes=BF16, description="a row a token"),
    "gate_weight": Tensor(shape=(n, k), dtypes=F32, description="gate.weight"),
    "e_score_correction_bias": Tensor(
        shape=(n,), dtypes=F32, description="e_score_correction_bias: added to the scores to pick only"
    ),
}
# and after them
ROUTING_SCALARS: dict[str, Tensor | Scalar] = {
    "top_k": Scalar(type=int, description="topk.topk_config.top_k: experts a token"),
    "expert_offset": Scalar(
        type=int,
        description=(
            "experts.moe_ep_rank * experts.num_local_experts: the first of the e experts this GPU holds, 0"
            " without expert parallel"
        ),
    ),
}
OUTPUT = Tensor(shape=(m, k), dtypes=BF16, description="this GPU's share of the MoE's output", mutable=True)


class MiniMaxM2MoEFp8(Operator):
    """The MoE of a MiniMax-M2 decoder layer of fp8 experts on one GPU of a tensor-parallel server, with or
    without expert parallel: sglang's MiniMaxM2MoE.forward_normal, from the gate to the experts' weighted
    sum, which the layer sums over the GPUs.
    """

    name = "sglang.minimax_m2_moe_fp8@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = sglang's MiniMaxM2MoE.forward_normal as a MiniMax-M2 server builds the layer on AMD"
            " GPUs with fp8 weights on a GPU whose fp8 is e4m3fn and aiter's fused MoE, with or without"
            " expert parallel but no all-to-all: the gate's logits hidden_states @ gate_weight.T are float32;"
            " a token's top_k experts of all n by the sigmoid of its logits plus e_score_correction_bias are"
            " weighed by their sigmoids over their sum; an expert is down(silu(gate(x)) * up(x)) of its rows"
            " of w13_weight and w2_weight, each linear's input quantized to fp8 per 128 columns as the"
            " checkpoint's activation scheme has it; output is the weighted sum on this GPU, of a token's"
            " experts among the e it holds, those from expert_offset on, and 0 for a token with none."
            " hidden_states is the method's argument, the rest what the layer holds: the gate's weight, the"
            " bias, the experts' weights as sglang keeps them after loading (aiter's shuffle_weight), TopK's"
            " top_k and which experts these are"
        ),
        inputs=GATE_INPUTS
        | {
            "w13_weight": Tensor(
                shape=(e, g, k),
                dtypes=FP8,
                description="experts.w13_weight, shuffled in 16 x 16 tiles and marked so",
            ),
            "w13_weight_scale_inv": Tensor(
                shape=(e, g_blocks, k_blocks),
                dtypes=F32,
                description="experts.w13_weight_scale_inv: a block's values over its codes",
            ),
            "w2_weight": Tensor(
                shape=(e, k, i),
                dtypes=FP8,
                description="experts.w2_weight, shuffled in 16 x 16 tiles and marked so",
            ),
            "w2_weight_scale_inv": Tensor(
                shape=(e, k_blocks, i_blocks),
                dtypes=F32,
                description="experts.w2_weight_scale_inv: a block's values over its codes",
            ),
        }
        | ROUTING_SCALARS,
        outputs={"output": OUTPUT},
    )

    reference = MiniMaxM2MoEFp8Reference
    baseline = MiniMaxM2MoEFp8Baseline
    initializer = MiniMaxM2MoEFp8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the experts' weights are marked shuffled and the sizes are those of the
        128-blocks and of gate and up.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            _shuffled(call)
            and _routed(call, sizes)
            and sizes["g"] == 2 * sizes["i"]
            and all(sizes[f"{name}_blocks"] * 128 == sizes[name] for name in ("g", "k", "i"))
        )


class MiniMaxM2MoEMxfp4(Operator):
    """As MiniMaxM2MoEFp8, of MXFP4 experts (Quark's W4A4 scheme) on a GPU with fp4."""

    name = "sglang.minimax_m2_moe_mxfp4@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = sglang's MiniMaxM2MoE.forward_normal as a MiniMax-M2 server builds the layer on AMD"
            " GPUs that have fp4, with Quark's MXFP4 weights and activations and aiter's fused MoE, with or"
            " without expert parallel but no all-to-all: the gate's logits hidden_states @ gate_weight.T are"
            " float32; a token's top_k experts of all n by the sigmoid of its logits plus"
            " e_score_correction_bias are weighed by their sigmoids over their sum; an expert is"
            " down(silu(gate(x)) * up(x)) of its rows of w13_weight and w2_weight, e2m1 values at a"
            " power-of-two scale per 32 of a row, each linear's input quantized so too, as aiter does; the"
            " last intermediate_pad of its gate rows, of its up rows and of its down columns are padding, 0"
            " as sglang's loader leaves them, which sglang has aiter"
            " leave out, so no part of the expert; output is the weighted sum on this GPU, of a token's"
            " experts among the e it holds, those from expert_offset on, and 0 for a token with none."
            " hidden_states is the method's argument, the rest what the layer holds: the gate's weight, the"
            " bias, the experts' weights and scales as sglang keeps them after loading (aiter's"
            " shuffle_weight and e8m0_shuffle), the experts' intermediate_pad, TopK's top_k and which"
            " experts these are"
        ),
        inputs=GATE_INPUTS
        | {
            "w13_weight": Tensor(
                shape=(e, g, k_bytes),
                dtypes=U8,
                description="experts.w13_weight: two e2m1 codes a byte, shuffled in 16 x 16 tiles, marked so",
            ),
            "w13_weight_scale": Tensor(
                shape=(e, g, k_groups),
                dtypes=U8,
                description="experts.w13_weight_scale: e8m0 bytes, as e8m0_shuffle leaves them",
            ),
            "w2_weight": Tensor(
                shape=(e, k, i_bytes),
                dtypes=U8,
                description="experts.w2_weight: two e2m1 codes a byte, shuffled in 16 x 16 tiles, marked so",
            ),
            "w2_weight_scale": Tensor(
                shape=(e, k, i_groups),
                dtypes=U8,
                description="experts.w2_weight_scale: e8m0 bytes, as e8m0_shuffle leaves them",
            ),
            "intermediate_pad": Scalar(
                type=int,
                description=(
                    "experts.intermediate_pad: the last of an expert's gate rows, up rows and down columns"
                    " that are padding, which sglang's loader leaves 0"
                ),
            ),
        }
        | ROUTING_SCALARS,
        outputs={"output": OUTPUT},
    )

    reference = MiniMaxM2MoEMxfp4Reference
    baseline = MiniMaxM2MoEMxfp4Baseline
    initializer = MiniMaxM2MoEMxfp4Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the experts' weights are marked shuffled, the sizes are those of the bytes,
        of the 32-groups and of gate and up, and the scales are whole tiles of e8m0_shuffle.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        sizes["i"] = sizes["g"] // 2  # an expert's intermediate size on this GPU, padding included
        return (
            _shuffled(call)
            and _routed(call, sizes)
            and all(sizes[f"{name}_bytes"] * 2 == sizes[name] for name in ("k", "i"))
            and all(sizes[f"{name}_groups"] * 32 == sizes[name] for name in ("k", "i"))
            and all(sizes[name] % 256 == 0 for name in ("k", "i"))
            and 0 <= call["intermediate_pad"] < sizes["i"]
            and call["intermediate_pad"] % 32 == 0
        )


def _shuffled(call: dict[str, Any]) -> bool:
    return all(getattr(call[name], "is_shuffled", False) is True for name in ("w13_weight", "w2_weight"))


def _routed(call: dict[str, Any], sizes: dict[str, int]) -> bool:
    """Whether the experts routed to and those held are among the n."""
    return 0 < call["top_k"] <= sizes["n"] and 0 <= call["expert_offset"] <= sizes["n"] - sizes["e"]
