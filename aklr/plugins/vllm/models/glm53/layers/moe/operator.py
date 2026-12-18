# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.glm53.layers.moe.baseline import Glm53MoEFp8Baseline, Glm53MoEMxfp4Baseline
from aklr.plugins.vllm.models.glm53.layers.moe.initializer import (
    Glm53MoEFp8Initializer,
    Glm53MoEMxfp4Initializer,
)
from aklr.plugins.vllm.models.glm53.layers.moe.reference import Glm53MoEFp8Reference, Glm53MoEMxfp4Reference

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)
FP8 = (torch.float8_e4m3fnuz,)
FP4X2 = (torch.float4_e2m1fn_x2,)  # a byte of two fp4 codes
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
k_bytes = Axis(name="k_bytes", description="bytes of k fp4 codes, two a byte")
i_bytes = Axis(name="i_bytes", description="bytes of an expert's intermediate size in fp4 codes, two a byte")
k_groups = Axis(name="k_groups", description="32-groups of k")
i_groups = Axis(name="i_groups", description="32-groups of an expert's intermediate size")


class Glm53MoEFp8(Operator):
    """The MoE of a GLM-5.3 decoder layer on one GPU of a tensor-parallel server: the forward of vLLM's
    DeepseekV2MoE, from the gate to the experts' weighted sum, which the next layer sums over the GPUs.
    """

    name = "vllm.glm53_moe_fp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = the forward of vLLM's DeepseekV2MoE as a GLM-5.3 server builds it with fp8 weights on"
            " a GPU whose fp8 is e4m3fnuz, aiter's fused MoE and the shared expert merged into the routed"
            " ones (VLLM_ROCM_USE_AITER and VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS), without expert or"
            " sequence parallel: the gate scores a token's n routed experts in float32 by the sigmoid of"
            " hidden_states @ gate_weight.T; its top_k of one group by score plus e_score_correction_bias"
            " are weighed by their scores over their sum times routed_scaling_factor, and the shared"
            " expert, slot n, at 1; an expert is down(silu(gate(x)) * up(x)) of its rows of w13_weight and"
            " w2_weight, each linear's input quantized to fp8 per 128 columns as the checkpoint's"
            " activation scheme has it; output is the weighted sum on this GPU. hidden_states and"
            " already_sequence_parallel are forward's arguments, the rest what the layer holds: the gate's"
            " weight and bias, the routed experts' weights as vLLM keeps them after loading (e4m3fnuz,"
            " aiter's shuffle_weight, the scales doubled), the router's top_k and routed_scaling_factor"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, k), dtypes=BF16, description="a row a token"),
            "already_sequence_parallel": Scalar(
                type=bool,
                values=(False,),
                description="forward's argument, of no effect in a server without sequence parallel",
            ),
            "gate_weight": Tensor(shape=(n, k), dtypes=BF16, description="gate.weight"),
            "e_score_correction_bias": Tensor(
                shape=(n,),
                dtypes=F32,
                description="gate.e_score_correction_bias: added to the scores to pick, never to weigh",
            ),
            "w13_weight": Tensor(
                shape=(e, g, k),
                dtypes=FP8,
                description="experts.routed_experts.w13_weight, shuffled in 16 x 16 tiles and marked so",
            ),
            "w13_weight_scale_inv": Tensor(
                shape=(e, g_blocks, k_blocks),
                dtypes=F32,
                description="experts.routed_experts.w13_weight_scale_inv: a block's values over its codes",
            ),
            "w2_weight": Tensor(
                shape=(e, k, i),
                dtypes=FP8,
                description="experts.routed_experts.w2_weight, shuffled in 16 x 16 tiles and marked so",
            ),
            "w2_weight_scale_inv": Tensor(
                shape=(e, k_blocks, i_blocks),
                dtypes=F32,
                description="experts.routed_experts.w2_weight_scale_inv: a block's values over its codes",
            ),
            "top_k": Scalar(type=int, description="experts.router.top_k: routed experts a token"),
            "routed_scaling_factor": Scalar(
                type=float,
                description="experts.router.routed_scaling_factor: times the routed experts' weights",
            ),
        },
        outputs={
            "output": Tensor(
                shape=(m, k), dtypes=BF16, description="this GPU's share of the MoE's output", mutable=True
            ),
        },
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
            getattr(call["w13_weight"], "is_shuffled", False) is True
            and getattr(call["w2_weight"], "is_shuffled", False) is True
            and sizes["e"] == sizes["n"] + 1
            and sizes["g"] == 2 * sizes["i"]
            and all(sizes[f"{name}_blocks"] * 128 == sizes[name] for name in ("g", "k", "i"))
            and 0 < call["top_k"] <= sizes["n"]
        )


class Glm53MoEMxfp4(Operator):
    """The MoE of a GLM-5.3 decoder layer whose experts are MXFP4, on one GPU of a tensor-parallel server:
    the forward of vLLM's DeepseekV2MoE, from the gate to the experts' weighted sum, which the next layer
    sums over the GPUs.
    """

    name = "vllm.glm53_moe_mxfp4@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = the forward of vLLM's DeepseekV2MoE as a GLM-5.3 server builds it on gfx950 with the"
            " experts' weights and inputs in MXFP4 (a Quark checkpoint: fp4 e2m1 values and an e8m0 scale"
            " per 32 columns), aiter's fused MoE and the shared expert merged into the routed ones"
            " (VLLM_ROCM_USE_AITER and VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS), without expert or"
            " sequence parallel: the gate scores a token's n routed experts in float32 by the sigmoid of"
            " hidden_states @ gate_weight.T; its top_k of one group by score plus e_score_correction_bias"
            " are weighed by their scores over their sum times routed_scaling_factor, and the shared"
            " expert, slot n, at 1; an expert is down(silu(gate(x)) * up(x)) of its rows of w13_weight and"
            " w2_weight, each linear's input quantized to MXFP4 as aiter does it: per 32 columns of a row"
            " at a scale of the least power of two not under their largest magnitude / 6, the values to"
            " the nearest fp4, the second linear's from float32; output is the weighted sum on this GPU."
            " hidden_states and already_sequence_parallel are forward's arguments, the rest what the layer"
            " holds: the gate's weight and bias, the routed experts' weights and scales as vLLM keeps them"
            " after loading (aiter's shuffle_weight and e8m0_shuffle), the router's top_k and"
            " routed_scaling_factor"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, k), dtypes=BF16, description="a row a token"),
            "already_sequence_parallel": Scalar(
                type=bool,
                values=(False,),
                description="forward's argument, of no effect in a server without sequence parallel",
            ),
            "gate_weight": Tensor(shape=(n, k), dtypes=BF16, description="gate.weight"),
            "e_score_correction_bias": Tensor(
                shape=(n,),
                dtypes=F32,
                description="gate.e_score_correction_bias: added to the scores to pick, never to weigh",
            ),
            "w13_weight": Tensor(
                shape=(e, g, k_bytes),
                dtypes=FP4X2,
                description=(
                    "experts.routed_experts.w13_weight: a byte two columns, the low nibble the first,"
                    " shuffled in tiles of 16 rows x 16 bytes and marked so"
                ),
            ),
            "w13_weight_scale": Tensor(
                shape=(e, g, k_groups),
                dtypes=U8,
                description=(
                    "experts.routed_experts.w13_weight_scale: e8m0, 2 ** (byte - 127) for 32 columns of a"
                    " row, in the order of aiter's e8m0_shuffle"
                ),
            ),
            "w2_weight": Tensor(
                shape=(e, k, i_bytes),
                dtypes=FP4X2,
                description=(
                    "experts.routed_experts.w2_weight: a byte two columns, the low nibble the first,"
                    " shuffled in tiles of 16 rows x 16 bytes and marked so"
                ),
            ),
            "w2_weight_scale": Tensor(
                shape=(e, k, i_groups),
                dtypes=U8,
                description=(
                    "experts.routed_experts.w2_weight_scale: e8m0, 2 ** (byte - 127) for 32 columns of a"
                    " row, in the order of aiter's e8m0_shuffle"
                ),
            ),
            "top_k": Scalar(type=int, description="experts.router.top_k: routed experts a token"),
            "routed_scaling_factor": Scalar(
                type=float,
                description="experts.router.routed_scaling_factor: times the routed experts' weights",
            ),
        },
        outputs={
            "output": Tensor(
                shape=(m, k), dtypes=BF16, description="this GPU's share of the MoE's output", mutable=True
            ),
        },
    )

    reference = Glm53MoEMxfp4Reference
    baseline = Glm53MoEMxfp4Baseline
    initializer = Glm53MoEMxfp4Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the experts' weights are marked shuffled, the slots are the routed experts
        and one shared, and the sizes are those of gate and up, of the bytes and the 32-groups, and whole
        in what the shuffles turn: 32 rows x 8 scales.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            getattr(call["w13_weight"], "is_shuffled", False) is True
            and getattr(call["w2_weight"], "is_shuffled", False) is True
            and sizes["e"] == sizes["n"] + 1
            and sizes["g"] == 2 * 2 * sizes["i_bytes"]  # gate and up, two columns a byte
            and sizes["k"] == 2 * sizes["k_bytes"]
            and all(sizes[f"{name}_bytes"] == 16 * sizes[f"{name}_groups"] for name in ("k", "i"))
            and all(sizes[name] % 32 == 0 for name in ("g", "k"))
            and all(sizes[f"{name}_groups"] % 8 == 0 for name in ("k", "i"))
            and 0 < call["top_k"] <= sizes["n"]
        )
