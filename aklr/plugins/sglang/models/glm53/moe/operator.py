# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.glm53.moe.baseline import Glm53MoEFp8Baseline, Glm53MoEMxfp4Baseline
from aklr.plugins.sglang.models.glm53.moe.initializer import (
    Glm53MoEFp8Initializer,
    Glm53MoEMxfp4Initializer,
)
from aklr.plugins.sglang.models.glm53.moe.reference import (
    Glm53MoEFp8Reference,
    Glm53MoEMxfp4Reference,
)

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)
FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)  # of gfx950 and of gfx942, whose fp8 differs
U8 = (torch.uint8,)

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="hidden size")
n = Axis(name="n", description="routed experts, which the gate scores")
e = Axis(name="e", description="expert slots: the routed experts, then the shared one")
g = Axis(
    name="g", description="rows of an expert's gate-up weight on this GPU: its gate rows, then its up rows"
)
i = Axis(name="i", description="an expert's intermediate size on this GPU")
g_blocks = Axis(name="g_blocks", description="128-blocks of g")
k_blocks = Axis(name="k_blocks", description="128-blocks of k")
i_blocks = Axis(name="i_blocks", description="128-blocks of i")
k_bytes = Axis(name="k_bytes", description="bytes of k MXFP4 values: k / 2")
k_groups = Axis(name="k_groups", description="32-groups of k")
i_bytes = Axis(name="i_bytes", description="bytes of an expert's intermediate size on this GPU, g / 4")
i_groups = Axis(name="i_groups", description="32-groups of an expert's intermediate size on this GPU")

# what forward_normal reads besides the experts' weights, the same in both formats
GATE_INPUTS: dict[str, Tensor | Scalar] = {
    "hidden_states": Tensor(shape=(m, k), dtypes=BF16, description="a row a token"),
    "gate_weight": Tensor(shape=(n, k), dtypes=BF16, description="gate.weight"),
    "e_score_correction_bias": Tensor(
        shape=(n,),
        dtypes=F32,
        description="gate.e_score_correction_bias: added to the scores to pick, never to weigh",
    ),
}
ROUTING_SCALARS: dict[str, Tensor | Scalar] = {
    "top_k": Scalar(type=int, description="top_k: routed experts a token"),
    "routed_scaling_factor": Scalar(
        type=float, description="routed_scaling_factor: times the routed experts' weights"
    ),
}
OUTPUTS = {
    "output": Tensor(
        shape=(m, k), dtypes=BF16, description="this GPU's share of the MoE's output", mutable=True
    ),
}


class Glm53MoEFp8(Operator):
    """The MoE of a GLM-5.3 decoder layer of fp8 experts on one GPU of a tensor-parallel server: the
    forward_normal of sglang's DeepseekV2MoE as its forward calls it for a decoder layer, from the gate to
    the experts' weighted sum, which the layer sums over the GPUs.
    """

    name = "sglang.glm53_moe_fp8@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = the forward_normal of sglang's DeepseekV2MoE as a GLM-5.3 server builds it on AMD GPUs"
            " with fp8 weights, aiter's fused MoE and the shared expert merged into the routed ones, without"
            " expert parallel, called as forward calls it for a decoder layer: the gate's logits"
            " hidden_states @ gate_weight.T are bf16; a token's top_k routed experts of one group by the"
            " sigmoid of its logits plus e_score_correction_bias are weighed by their sigmoids over their sum"
            " times routed_scaling_factor, and the shared expert, slot n, at 1; an expert is"
            " down(silu(gate(x)) * up(x)) of its rows of w13_weight and w2_weight, each linear's input"
            " quantized to fp8 per 128 columns as the checkpoint's activation scheme has it; output is the"
            " weighted sum on this GPU. hidden_states is forward_normal's argument, the rest what the layer"
            " holds: the gate's weight and bias, the experts' weights as sglang keeps them after loading"
            " (aiter's shuffle_weight of the checkpoint's e4m3fn; on a GPU whose fp8 is e4m3fnuz, of that"
            " dtype with the scales doubled), its top_k and routed_scaling_factor"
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
        outputs=OUTPUTS,
    )

    reference = Glm53MoEFp8Reference
    baseline = Glm53MoEFp8Baseline
    initializer = Glm53MoEFp8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the experts' weights are marked shuffled, the slots are the routed experts
        and one shared, and the sizes are those of the 128-blocks and of gate and up.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            _supports_experts(call, sizes)
            and sizes["g"] == 2 * sizes["i"]
            and all(sizes[f"{name}_blocks"] * 128 == sizes[name] for name in ("g", "k", "i"))
        )


class Glm53MoEMxfp4(Operator):
    """As Glm53MoEFp8, of MXFP4 experts: a GLM-5.2 server of Quark MXFP4 weights and activations on gfx950."""

    name = "sglang.glm53_moe_mxfp4@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = the forward_normal of sglang's DeepseekV2MoE as a GLM-5.2 server builds it on gfx950"
            " with Quark MXFP4 weights and activations, aiter's fused MoE and the shared expert merged into"
            " the routed ones, without expert parallel, called as forward calls it for a decoder layer: the"
            " gate's logits hidden_states @ gate_weight.T are bf16; a token's top_k routed experts of one"
            " group by the sigmoid of its logits plus e_score_correction_bias are weighed by their sigmoids"
            " over their sum times routed_scaling_factor, and the shared expert, slot n, at 1; an expert is"
            " down(silu(gate(x)) * up(x)) of its rows of w13_weight and w2_weight, each linear's input"
            " quantized to MXFP4 per 32 values as aiter's fused MoE does; output is the weighted sum on"
            " this GPU. hidden_states is forward_normal's argument, the rest what the layer holds: the"
            " gate's weight and bias, the experts' weights and scales as sglang keeps them after loading"
            " (bytes of two MXFP4 values, aiter's shuffle_weight; e8m0 scales, aiter's e8m0_shuffle), its"
            " top_k and routed_scaling_factor"
        ),
        inputs=GATE_INPUTS
        | {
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
        }
        | ROUTING_SCALARS,
        outputs=OUTPUTS,
    )

    reference = Glm53MoEMxfp4Reference
    baseline = Glm53MoEMxfp4Baseline
    initializer = Glm53MoEMxfp4Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Glm53MoEFp8's, the sizes those of the bytes, of the 32-groups and of gate and up."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            _supports_experts(call, sizes)
            and sizes["g"] == 4 * sizes["i_bytes"]
            and sizes["k"] == 2 * sizes["k_bytes"] == 32 * sizes["k_groups"]
            and sizes["i_bytes"] == 16 * sizes["i_groups"]
        )


def _supports_experts(call: dict[str, Any], sizes: dict[str, int]) -> bool:
    return (
        all(getattr(call[name], "is_shuffled", False) is True for name in ("w13_weight", "w2_weight"))
        and sizes["e"] == sizes["n"] + 1
        and 0 < call["top_k"] <= sizes["n"]
    )
