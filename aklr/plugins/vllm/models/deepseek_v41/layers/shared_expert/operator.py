# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.deepseek_v41.layers.shared_expert.baseline import (
    DeepseekV41SharedExpertMxfp8Baseline,
)
from aklr.plugins.vllm.models.deepseek_v41.layers.shared_expert.initializer import (
    DeepseekV41SharedExpertMxfp8Initializer,
)
from aklr.plugins.vllm.models.deepseek_v41.layers.shared_expert.reference import (
    DeepseekV41SharedExpertMxfp8Reference,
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
gate_up_blocks = Axis(name="gate_up_blocks", description="32-blocks of gate_up")
hidden_blocks = Axis(name="hidden_blocks", description="32-blocks of hidden")
intermediate_blocks = Axis(name="intermediate_blocks", description="32-blocks of intermediate")


class DeepseekV41SharedExpertMxfp8(Operator):
    """The shared expert of a DeepSeek-V4.1 MoE whose linears are MXFP8 of 32 x 32 blocks."""

    name = "vllm.deepseek_v41_shared_expert_mxfp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="out = down_proj(SiluAndMulWithClamp(gate_up_proj(x))): DeepseekV4MLP.forward of the"
        " shared expert of a DeepSeek-V4.1 MoE, on one GPU, its linears those vLLM gives a checkpoint of"
        " weight_block_size [32, 32] and e8m0 scales (DeepseekV4FP8Config, expert_dtype fp4):"
        " ModelOptLinearMethod on RocmDotScaledMxfp8LinearKernel, which keeps one scale per 32 x 32 block"
        " of the weight. Each linear's input is quantized as vLLM's mxfp8_e4m3_quantize does it, per 32"
        " columns of a row: the exponent is ceil(log2(largest magnitude / 448)), at least -127 and at most"
        " 127, and each value times 2^-exponent is rounded to float8_e4m3fn. A linear multiplies those by"
        " the weight's values, its codes times their block's scale, sums in float32 and rounds to"
        " bfloat16: gate_up_proj on aiter's gemm_a8w8_blockscale_bpreshuffle where its weight is"
        " preshuffled, else on vLLM's Triton GEMM of tl.dot_scaled. gate_up_proj's product is split into"
        " gate and up, and gate * sigmoid(gate) * up of gate clamped to at most swiglu_limit and up to"
        " [-swiglu_limit, swiglu_limit] is rounded to bfloat16 (vLLM's silu_and_mul_mxfp8 computes it and"
        " quantizes it for down_proj at once); down_proj's product is out, in bfloat16. down_proj does not"
        " sum over the GPUs (reduce_results=False): the MoE adds out to the routed experts' share on this"
        " GPU. x is forward's argument, the rest what the layer holds after vLLM processed its weights, and"
        " act_fn.swiglu_limit.",
        inputs={
            "x": Tensor(
                shape=(tokens, hidden), dtypes=(torch.bfloat16,), description="the MoE's input, normalized"
            ),
            "gate_up_weight": Tensor(
                shape=(gate_up, hidden),
                # vLLM's native MX kernels run on gfx95x alone, whose fp8 is e4m3fn
                dtypes=(torch.float8_e4m3fn,),
                description=(
                    "gate_up_proj's fp8 codes as its GEMM reads them: gate_up_proj.weight_preshuffled where"
                    " vLLM preshuffled the weight (in aiter's shuffle_weight layout (16, 16): in tiles of 16"
                    " x 16, a row of tiles after another, each tile row by row), else gate_up_proj.weight,"
                    " row by row; the gate's rows, then the up's"
                ),
            ),
            "gate_up_scale": Tensor(
                shape=(gate_up_blocks, hidden_blocks),
                dtypes=(torch.uint8,),
                description=(
                    "gate_up_proj.weight_scale: per 32 x 32 block of the weight, the e8m0 exponent of its"
                    " scale, a block's values being its codes times 2^(exponent - 127)"
                ),
            ),
            "gate_up_preshuffled": Scalar(
                type=bool,
                description=(
                    "whether gate_up_proj's GEMM reads a preshuffled weight: gate_up_proj.weight_preshuffled"
                    " is not None"
                ),
            ),
            "down_weight": Tensor(
                shape=(hidden, intermediate),
                dtypes=(torch.float8_e4m3fn,),
                description=(
                    "down_proj's fp8 codes as its GEMM reads them: down_proj.weight_preshuffled where vLLM"
                    " preshuffled the weight (in aiter's shuffle_weight layout (16, 16): in tiles of 16 x 16,"
                    " a row of tiles after another, each tile row by row), else down_proj.weight, row by row"
                ),
            ),
            "down_scale": Tensor(
                shape=(hidden_blocks, intermediate_blocks),
                dtypes=(torch.uint8,),
                description=(
                    "down_proj.weight_scale: per 32 x 32 block of the weight, the e8m0 exponent of its scale,"
                    " a block's values being its codes times 2^(exponent - 127)"
                ),
            ),
            "down_preshuffled": Scalar(
                type=bool,
                description=(
                    "whether down_proj's GEMM reads a preshuffled weight: down_proj.weight_preshuffled is not"
                    " None"
                ),
            ),
            "swiglu_limit": Scalar(type=float, description="act_fn.swiglu_limit: the config's swiglu_limit"),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                description="the shared expert's output on this GPU",
                mutable=True,
            ),
        },
    )

    reference = DeepseekV41SharedExpertMxfp8Reference
    baseline = DeepseekV41SharedExpertMxfp8Baseline
    initializer = DeepseekV41SharedExpertMxfp8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and gate_up has a gate's and an up's row for each column of down_weight."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return sizes["gate_up"] == 2 * sizes["intermediate"] and all(
            sizes[f"{name}_blocks"] * 32 == sizes[name] for name in ("gate_up", "hidden", "intermediate")
        )
