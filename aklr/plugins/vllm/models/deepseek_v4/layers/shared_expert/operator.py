# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.deepseek_v4.layers.shared_expert.baseline import (
    DeepseekV4SharedExpertFp8Baseline,
    DeepseekV4SharedExpertFp8PreshuffledBaseline,
)
from aklr.plugins.vllm.models.deepseek_v4.layers.shared_expert.initializer import (
    DeepseekV4SharedExpertFp8Initializer,
    DeepseekV4SharedExpertFp8PreshuffledInitializer,
)
from aklr.plugins.vllm.models.deepseek_v4.layers.shared_expert.reference import (
    DeepseekV4SharedExpertFp8PreshuffledReference,
    DeepseekV4SharedExpertFp8Reference,
)

tokens = Axis(name="tokens", description="rows of x: the tokens of the step, or of a draft's step")
hidden = Axis(name="hidden", description="the model's hidden_size")
gate_up = Axis(
    name="gate_up", description="gate_up_proj's rows on this GPU: the gate's, then the up's, 2 * intermediate"
)
intermediate = Axis(
    name="intermediate",
    description="the shared expert's intermediate size on this GPU: moe_intermediate_size * n_shared_experts"
    " over the tensor parallel size",
)
gate_up_blocks = Axis(name="gate_up_blocks", description="128-blocks of gate_up")
hidden_blocks = Axis(name="hidden_blocks", description="128-blocks of hidden")
intermediate_blocks = Axis(name="intermediate_blocks", description="128-blocks of intermediate")


def _inputs(gate_up_weight: str, gate_up_scale: str) -> dict[str, Tensor | Scalar]:
    """The operators' inputs, but for what gate_up_weight and gate_up_scale say of the gate-up weight."""
    return {
        "x": Tensor(
            shape=(tokens, hidden), dtypes=(torch.bfloat16,), description="the MoE's input, normalized"
        ),
        "gate_up_weight": Tensor(
            shape=(gate_up, hidden),
            dtypes=(torch.float8_e4m3fn, torch.float8_e4m3fnuz),
            description=gate_up_weight,
        ),
        "gate_up_scale": Tensor(
            shape=(gate_up_blocks, hidden_blocks), dtypes=(torch.float32,), description=gate_up_scale
        ),
        "down_weight": Tensor(
            shape=(hidden, intermediate),
            dtypes=(torch.float8_e4m3fn, torch.float8_e4m3fnuz),
            description="down_proj.weight",
        ),
        "down_scale": Tensor(
            shape=(hidden_blocks, intermediate_blocks),
            dtypes=(torch.float32,),
            description="down_proj.weight_scale_inv: a block's values over its codes",
        ),
        "swiglu_limit": Scalar(type=float, description="act_fn.swiglu_limit: the config's swiglu_limit"),
    }


class _DeepseekV4SharedExpertFp8(Operator):
    """What the two layouts of the gate-up weight share: the checks of a call's sizes."""

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, with weights of one fp8 whose sizes and 128-blocks agree."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            sizes["gate_up"] == 2 * sizes["intermediate"]
            and call["gate_up_weight"].dtype == call["down_weight"].dtype
            and all(
                sizes[f"{name}_blocks"] * 128 == sizes[name] for name in ("gate_up", "hidden", "intermediate")
            )
        )


class DeepseekV4SharedExpertFp8(_DeepseekV4SharedExpertFp8):
    """The shared expert of a DeepSeek-V4 MoE whose gate-up weight is row by row."""

    name = "vllm.deepseek_v4_shared_expert_fp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = down_proj(SiluAndMulWithClamp(gate_up_proj(x))): DeepseekV4MLP.forward of the"
            " shared expert of a DeepSeek-V4 MoE, its linears block-128 fp8 (the checkpoint's"
            " DeepseekV4FP8Config), on one GPU. Each linear's input is quantized as vLLM quantizes it,"
            " per 128 columns of a row to fp8 at a scale of their largest magnitude over the fp8's"
            " largest, and multiplied by the weight's values, its fp8 codes times the scale of their"
            " 128 x 128 block; gate_up_proj's product is rounded to bfloat16, split into gate and up,"
            " and gate * sigmoid(gate) * up of gate clamped to at most swiglu_limit and up to"
            " [-swiglu_limit, swiglu_limit] is rounded to bfloat16 again; down_proj's product is out,"
            " in bfloat16. down_proj does not sum over the GPUs (reduce_results=False): the MoE adds"
            " out to the routed experts' share on this GPU. x is forward's argument, the rest what the"
            " layer holds after vLLM processed its weights: the weights fp8, row by row unless said"
            " otherwise, the scales float32 (aiter's linear kernel widens the checkpoint's e8m0 ones),"
            " and act_fn.swiglu_limit. gate_up_proj is vLLM's linear (aiter's gemm_a8w8_blockscale"
            " where aiter's linear is on) on gate_up_proj.weight and weight_scale_inv."
        ),
        inputs=_inputs(
            "gate_up_proj.weight: the gate's rows, then the up's",
            "gate_up_proj.weight_scale_inv: a block's values over its codes",
        ),
        outputs={
            "out": Tensor(
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                description="the shared expert's output on this GPU",
                mutable=True,
            ),
        },
    )

    reference = DeepseekV4SharedExpertFp8Reference
    baseline = DeepseekV4SharedExpertFp8Baseline
    initializer = DeepseekV4SharedExpertFp8Initializer


class DeepseekV4SharedExpertFp8Preshuffled(_DeepseekV4SharedExpertFp8):
    """The shared expert of a decoder layer of the DeepSeek-V4 main model."""

    name = "vllm.deepseek_v4_shared_expert_fp8_preshuffled@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = down_proj(SiluAndMulWithClamp(gate_up_proj(x))): DeepseekV4MLP.forward of the"
            " shared expert of a DeepSeek-V4 MoE, its linears block-128 fp8 (the checkpoint's"
            " DeepseekV4FP8Config), on one GPU. Each linear's input is quantized as vLLM quantizes it,"
            " per 128 columns of a row to fp8 at a scale of their largest magnitude over the fp8's"
            " largest, and multiplied by the weight's values, its fp8 codes times the scale of their"
            " 128 x 128 block; gate_up_proj's product is rounded to bfloat16, split into gate and up,"
            " and gate * sigmoid(gate) * up of gate clamped to at most swiglu_limit and up to"
            " [-swiglu_limit, swiglu_limit] is rounded to bfloat16 again; down_proj's product is out,"
            " in bfloat16. down_proj does not sum over the GPUs (reduce_results=False): the MoE adds"
            " out to the routed experts' share on this GPU. x is forward's argument, the rest what the"
            " layer holds after vLLM processed its weights: the weights fp8, row by row unless said"
            " otherwise, the scales float32 (aiter's linear kernel widens the checkpoint's e8m0 ones),"
            " and act_fn.swiglu_limit. gate_up_proj is aiter's group_fp8_quant and"
            " gemm_a8w8_blockscale_bpreshuffle on gate_up_proj.weight as aiter's shuffle_weight with"
            " layout (16, 16) leaves it and _gateup_scale."
        ),
        inputs=_inputs(
            "gate_up_proj.weight in aiter's shuffle_weight layout (16, 16): in tiles of 16 x 16, a row of"
            " tiles after another, each tile row by row; the gate's rows, then the up's",
            "the layer's _gateup_scale: gate_up_proj's scale widened to float32, a block's values over its"
            " codes",
        ),
        outputs={
            "out": Tensor(
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                description="the shared expert's output on this GPU",
                mutable=True,
            ),
        },
    )

    reference = DeepseekV4SharedExpertFp8PreshuffledReference
    baseline = DeepseekV4SharedExpertFp8PreshuffledBaseline
    initializer = DeepseekV4SharedExpertFp8PreshuffledInitializer
